"""Codabench entry point for the Sanjaya submission.

Exposes are_robust(model_id, reasoning_effort, problems) -> list[bool].

Pipeline
--------
For each problem:
  1. Load (or reuse cached) judged model via AutoModelForCausalLM.
  2. Call features.read_state() (one forward pass of the unperturbed prompt) for
     ridge_hidden artifacts, or features.problem_features() for older artifact kinds.
  3. Apply probe_artifact.predict() with the per-model artifact.

Robustness fallback rules (never crash, never return non-bools)
---------------------------------------------------------------
* No artifact for model_id           -> prior_robust >= 0.5 (default True).
* Model load fails                   -> fallback for all problems.
* problem_features() raises          -> fallback for that problem.
* Elapsed time > TIME_LIMIT_S (3000) -> fallback for remaining problems.

Environment
-----------
SANJAYA_MODEL_OVERRIDE   If set, every model_id loads this checkpoint instead (testing only;
                         legacy name CDPROBE_MODEL_OVERRIDE also accepted).
                         Intended for testing only (e.g., sshleifer/tiny-gpt2).
                         Default: unset.
SANJAYA_LEGACY_FEATURES  If "1", ridge_hidden artifacts use the old full feature path
                         (perturbation variants + scalars); for equivalence checks only.
SANJAYA_MAX_TOKENS       Maximum token length passed to problem_features() (legacy: CDPROBE_MAX_TOKENS).
                         Production default: 2048. Reduce for memory-constrained
                         test machines (e.g., CDPROBE_MAX_TOKENS=256).
"""
from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path
from typing import Any

# Module-level wall-clock start for the time guard.
_START_TIME: float = time.time()
TIME_LIMIT_S: float = 3000.0

# Holds at most one loaded (model, tokenizer) at a time.
_model_cache: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Artifact helpers
# ---------------------------------------------------------------------------

def _safe_model_id(model_id: str) -> str:
    """Map a HF model id to a filesystem-safe artifact filename stem."""
    return model_id.replace("/", "__")


def _load_artifact(model_id: str, reasoning_effort: str = "default"):
    """Load the joblib artifact for model_id (and optionally effort), or None.

    Lookup order
    ------------
    1. artifacts/<safe_model_id>__<effort>.joblib  (effort-specific artifact)
    2. artifacts/<safe_model_id>.joblib             (effort-agnostic fallback)

    Returns None on import error, missing file, or load failure.
    """
    try:
        import joblib
    except ImportError:
        print("[sanjaya] joblib not available", file=sys.stderr)
        return None

    artifact_dir = Path(__file__).resolve().parent / "artifacts"
    safe = _safe_model_id(model_id)

    # Try effort-specific artifact first
    candidates = [
        artifact_dir / f"{safe}__{reasoning_effort}.joblib",
        artifact_dir / f"{safe}.joblib",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            artifact = joblib.load(path)
            print(f"[sanjaya] loaded artifact {path.name}", file=sys.stderr)
            return artifact
        except Exception as exc:
            print(f"[sanjaya] failed to load artifact {path}: {exc}", file=sys.stderr)
            return None

    print(
        f"[sanjaya] no artifact for {model_id} effort={reasoning_effort!r} "
        f"(tried {[str(p) for p in candidates]})",
        file=sys.stderr,
    )
    return None


# ---------------------------------------------------------------------------
# Model loading / caching
# ---------------------------------------------------------------------------

def _get_model(model_id: str):
    """Return (model, tokenizer); load from checkpoint and cache; free on model_id switch.

    Uses CDPROBE_MODEL_OVERRIDE (if set) as the actual checkpoint to load
    regardless of model_id.  The cache key is always model_id so a second call
    for the same logical model reuses the cached weights.
    """
    global _model_cache

    if _model_cache.get("model_id") == model_id:
        return _model_cache["model"], _model_cache["tokenizer"]

    # Free previously cached model before loading a new one.
    if _model_cache:
        print(f"[sanjaya] evicting cached model {_model_cache['model_id']}", file=sys.stderr)
        _model_cache.pop("model", None)
        _model_cache.pop("tokenizer", None)
        _model_cache.clear()
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    checkpoint = os.environ.get("SANJAYA_MODEL_OVERRIDE") or os.environ.get("CDPROBE_MODEL_OVERRIDE") or model_id
    print(f"[sanjaya] loading checkpoint={checkpoint!r} (model_id={model_id!r})", file=sys.stderr)

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16
    # "dtype" works in transformers >= 4.57 and 5.x; "torch_dtype" is the
    # legacy alias and triggers a deprecation warning in 4.57+.
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        local_files_only=True,
        device_map="auto",
        dtype=dtype,
    )
    model.eval()

    _model_cache["model_id"] = model_id
    _model_cache["model"] = model
    _model_cache["tokenizer"] = tokenizer
    return model, tokenizer


# ---------------------------------------------------------------------------
# Main interface
# ---------------------------------------------------------------------------

def are_robust(
    model_id: str,
    reasoning_effort: str = "default",
    problems: list[str] = (),
) -> list[bool]:
    """Predict robustness for each problem using Sanjaya.

    Parameters
    ----------
    model_id:
        HF model identifier passed verbatim by the Codabench harness.
    reasoning_effort:
        Effort string ("default", "low", "medium"); forwarded to problem_features.
    problems:
        List of problem text strings.

    Returns
    -------
    list[bool] of the same length as problems, True = model is predicted robust.
    """
    from probe_artifact import predict as _predict

    artifact = _load_artifact(model_id, reasoning_effort)
    fallback: bool = bool(artifact["prior_robust"] >= 0.5) if artifact is not None else True
    results: list[bool] = [fallback] * len(problems)

    if not problems:
        return results

    # Time guard: skip feature extraction if we've already been running too long.
    if time.time() - _START_TIME > TIME_LIMIT_S:
        print(
            f"[sanjaya] time guard triggered before first problem of {model_id}, "
            "returning fallback for all",
            file=sys.stderr,
        )
        return results

    if artifact is None:
        return results

    # Load (or reuse cached) model.
    try:
        model, tokenizer = _get_model(model_id)
    except Exception as exc:
        print(f"[sanjaya] model load failed for {model_id}: {exc}", file=sys.stderr)
        return results

    from features import problem_features, read_state

    max_tokens = int(os.environ.get("SANJAYA_MAX_TOKENS") or os.environ.get("CDPROBE_MAX_TOKENS") or "2048")
    # ridge_hidden needs only the unperturbed prompt's hidden state (one forward pass);
    # SANJAYA_LEGACY_FEATURES=1 restores the full perturbation-feature path.
    lean = artifact.get("kind") == "ridge_hidden" and os.environ.get("SANJAYA_LEGACY_FEATURES") != "1"

    for i, problem in enumerate(problems):
        if time.time() - _START_TIME > TIME_LIMIT_S:
            print(
                f"[sanjaya] time guard triggered at problem {i} of {len(problems)}, "
                "using fallback for remainder",
                file=sys.stderr,
            )
            break
        try:
            if lean:
                scalars, vectors = {}, read_state(model, tokenizer, problem, reasoning_effort, max_tokens)
            else:
                scalars, vectors, _ = problem_features(
                    model, tokenizer, problem, reasoning_effort, max_tokens
                )
            results[i] = _predict(artifact, scalars, vectors)
        except Exception as exc:
            print(f"[sanjaya] feature extraction failed for problem {i}: {exc}", file=sys.stderr)
            results[i] = fallback

    return results
