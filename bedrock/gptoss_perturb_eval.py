"""Perturbation evaluation of openai/gpt-oss-120b via AWS Bedrock.

Selects ``openai/gpt-oss-120b`` rows from ``data/train-main-v2.parquet``,
builds rule-based variants (rename/distract/typos/rephrase/domain) using
``cd_probe/perturb.make_variants``, samples K=8 responses for the original
problem and K=4 per variant, then aggregates per-row accuracy to estimate
max_drop.  Estimated max_drop is compared against official labels via
Spearman correlation, balanced accuracy and AUC.

Model: openai.gpt-oss-120b-1:0 on AWS Bedrock us-east-1.
Pricing estimate: $0.15/1M input tokens, $0.60/1M output tokens.

Artifacts:
  artifacts/bedrock_gptoss/calls.jsonl      -- one JSON line per API call
  artifacts/bedrock_gptoss/summary.parquet  -- per-row aggregates

Usage::

    python bedrock/gptoss_perturb_eval.py [--smoke] [--workers N]

    --smoke  run only 2 rows x K=2 to verify parsing
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import boto3
import numpy as np
import pandas as pd
from botocore.config import Config as BotocoreConfig
from botocore.exceptions import ClientError

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(os.environ.get("SANJAYA_ROOT") or Path(__file__).resolve().parent.parent)
sys.path.insert(0, str(REPO_ROOT / "cd_probe"))
from perturb import make_variants  # noqa: E402 (must be after sys.path)

DATA_PATH = REPO_ROOT / "data" / "train-main-v2.parquet"
ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "bedrock_gptoss"
CALLS_PATH = ARTIFACTS_DIR / "calls.jsonl"
SUMMARY_PATH = ARTIFACTS_DIR / "summary.parquet"

MODEL_ID = os.environ.get("GPTOSS_MODEL_ID", "openai.gpt-oss-120b-1:0")  # hosted gpt-oss-120b endpoint id
REGION = os.environ.get("GPTOSS_REGION") or os.environ.get("AWS_REGION") or "us-east-1"
INSTRUCTION = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."

# Cost estimate constants (USD per token)
INPUT_COST_PER_TOKEN = 0.15 / 1_000_000
OUTPUT_COST_PER_TOKEN = 0.60 / 1_000_000
BUDGET_USD = 15.0


# ---------------------------------------------------------------------------
# Bedrock client
# ---------------------------------------------------------------------------
def get_client() -> Any:
    # read_timeout=600s to handle long high-effort reasoning responses;
    # connect_timeout=10s to fail fast on connection issues.
    cfg = BotocoreConfig(read_timeout=600, connect_timeout=10)
    return boto3.client("bedrock-runtime", region_name=REGION, config=cfg)


# ---------------------------------------------------------------------------
# Reasoning-effort detection
# ---------------------------------------------------------------------------
def _call_once(client: Any, messages: list[dict], system: str | None,
               effort: str | None, max_tokens: int) -> dict:
    """Single Bedrock call; returns the raw response dict."""
    body: dict[str, Any] = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "logprobs": True,
        "top_logprobs": 3,
    }
    if effort:
        body["reasoning_effort"] = effort
    if system:
        body["system"] = system
    resp = client.invoke_model(
        modelId=MODEL_ID,
        body=json.dumps(body),
        contentType="application/json",
        accept="application/json",
    )
    return json.loads(resp["body"].read())


def detect_reasoning_effort_mechanism(client: Any, problem: str) -> str:
    """Return 'body' if reasoning_effort field is accepted, else 'system'."""
    msg = [{"role": "user", "content": problem + INSTRUCTION}]
    try:
        r_high = _call_once(client, msg, None, "high", 500)
        r_low = _call_once(client, msg, None, "low", 500)
        high_content = r_high["choices"][0]["message"]["content"]
        low_content = r_low["choices"][0]["message"]["content"]
        high_len = len(high_content)
        low_len = len(low_content)
        print(f"  [effort-detect] body field: high={high_len} chars, low={low_len} chars")
        if high_len >= low_len:
            print("  [effort-detect] body reasoning_effort accepted and effective")
            return "body"
        else:
            print(f"  [effort-detect] WARNING: high ({high_len}) < low ({low_len}) — "
                  "body field may not control effort; falling through to 'body' anyway")
            return "body"
    except Exception as exc:
        print(f"  [effort-detect] body field failed ({exc}); trying system message")
        # Try system message approach
        try:
            r_high = _call_once(client, msg, "Reasoning: high", None, 500)
            r_low = _call_once(client, msg, "Reasoning: low", None, 500)
            high_len = len(r_high["choices"][0]["message"]["content"])
            low_len = len(r_low["choices"][0]["message"]["content"])
            print(f"  [effort-detect] system msg: high={high_len} chars, low={low_len} chars")
            return "system"
        except Exception as exc2:
            print(f"  [effort-detect] system message also failed ({exc2}); defaulting to body")
            return "body"


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------
def extract_boxed(text: str) -> str | None:
    """Extract the last \\boxed{...} answer, handling nested braces."""
    idx = text.rfind(r"\boxed{")
    if idx == -1:
        return None
    depth = 0
    start = idx + len(r"\boxed{") - 1  # pointing at the opening {
    i = start
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i]
    return None


def normalise_answer(ans: str) -> str:
    """Strip whitespace, dollar signs, trailing .0 ."""
    ans = ans.strip().strip("$").strip()
    if re.match(r"^-?\d+\.0+$", ans):
        ans = ans.split(".")[0]
    return ans


# ---------------------------------------------------------------------------
# Logprob statistics
# ---------------------------------------------------------------------------
def compute_logprob_stats(logprobs_content: list[dict]) -> dict[str, float]:
    """Compute per-call token-level logprob statistics from the API response."""
    if not logprobs_content:
        return {
            "mean_logprob": float("nan"), "min_logprob": float("nan"),
            "std_logprob": float("nan"), "min20_logprob": float("nan"),
            "mean_top1_prob": float("nan"), "mean_top1_top2_margin": float("nan"),
            "frac_selected_is_top1": float("nan"), "frac_high_conf": float("nan"),
            "frac_low_conf": float("nan"), "n_tokens": 0,
        }
    lps = []
    top1_probs = []
    margins = []
    is_top1 = []
    high_conf = []
    low_conf = []
    for tok in logprobs_content:
        lp = tok.get("logprob", None)
        if lp is None:
            continue
        lps.append(lp)
        p = math.exp(lp)
        high_conf.append(float(p >= 0.9))
        low_conf.append(float(p <= 0.1))
        tops = tok.get("top_logprobs", [])
        if tops:
            top1_lp = tops[0]["logprob"]
            top1_probs.append(math.exp(top1_lp))
            is_top1.append(float(abs(lp - top1_lp) < 1e-6))
            if len(tops) >= 2:
                margins.append(math.exp(top1_lp) - math.exp(tops[1]["logprob"]))
    n = len(lps)
    if n == 0:
        return {
            "mean_logprob": float("nan"), "min_logprob": float("nan"),
            "std_logprob": float("nan"), "min20_logprob": float("nan"),
            "mean_top1_prob": float("nan"), "mean_top1_top2_margin": float("nan"),
            "frac_selected_is_top1": float("nan"), "frac_high_conf": float("nan"),
            "frac_low_conf": float("nan"), "n_tokens": 0,
        }
    arr = np.array(lps)
    k = max(1, int(math.ceil(0.20 * n)))
    return {
        "mean_logprob": float(arr.mean()),
        "min_logprob": float(arr.min()),
        "std_logprob": float(arr.std()) if n > 1 else 0.0,
        "min20_logprob": float(np.sort(arr)[:k].mean()),
        "mean_top1_prob": float(np.mean(top1_probs)) if top1_probs else float("nan"),
        "mean_top1_top2_margin": float(np.mean(margins)) if margins else float("nan"),
        "frac_selected_is_top1": float(np.mean(is_top1)) if is_top1 else float("nan"),
        "frac_high_conf": float(np.mean(high_conf)),
        "frac_low_conf": float(np.mean(low_conf)),
        "n_tokens": n,
    }


# ---------------------------------------------------------------------------
# Resumable call log
# ---------------------------------------------------------------------------
def load_done_keys(path: Path) -> set[tuple]:
    """Load already-completed (row_index, effort, variant, sample_idx) keys."""
    done = set()
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done.add((rec["row_index"], rec["effort"], rec["variant"], rec["sample_idx"]))
            except Exception:
                pass
    return done


def append_call(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Single API call with exponential backoff
# ---------------------------------------------------------------------------
def call_with_backoff(
    client: Any,
    messages: list[dict],
    system: str | None,
    effort_body: str | None,
    max_tokens: int,
    max_retries: int = 6,
) -> dict:
    """Call Bedrock with retry on throttle/service-unavailable."""
    delay = 2.0
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            return _call_once(client, messages, system, effort_body, max_tokens)
        except ClientError as exc:
            code = exc.response["Error"]["Code"]
            if code in ("ThrottlingException", "ServiceUnavailableException",
                        "ModelErrorException", "InternalServerException"):
                jitter = random.uniform(0, delay * 0.3)
                print(f"    [retry {attempt+1}/{max_retries}] {code}, sleeping {delay:.1f}s")
                time.sleep(delay + jitter)
                delay = min(delay * 2, 120.0)
                last_exc = exc
            else:
                raise
        except Exception as exc:
            jitter = random.uniform(0, delay * 0.3)
            print(f"    [retry {attempt+1}/{max_retries}] {type(exc).__name__}: {exc}, "
                  f"sleeping {delay:.1f}s")
            time.sleep(delay + jitter)
            delay = min(delay * 2, 120.0)
            last_exc = exc
    raise RuntimeError(f"Max retries exceeded") from last_exc


# ---------------------------------------------------------------------------
# Build work items
# ---------------------------------------------------------------------------
def build_work_items(df: pd.DataFrame, k_orig: int, k_var: int) -> list[dict]:
    """Return a flat list of call specs to execute."""
    items = []
    for row_index, row in df.iterrows():
        problem = row["problem"]
        effort = row["reasoning_effort"]
        variants = make_variants(problem)
        for variant, text in variants.items():
            if text is None:
                continue
            k = k_orig if variant == "original" else k_var
            for s in range(k):
                items.append({
                    "row_index": int(row_index),
                    "effort": effort,
                    "problem": problem,
                    "variant": variant,
                    "variant_text": text,
                    "sample_idx": s,
                    "is_robust": row["is_robust"],
                    "max_drop_official": row["max_drop"],
                })
    return items


# ---------------------------------------------------------------------------
# Execute one call item
# ---------------------------------------------------------------------------
def execute_item(
    item: dict,
    client: Any,
    effort_mechanism: str,
    max_tokens: int,
) -> dict:
    """Run one API call and return a complete record dict."""
    messages = [{"role": "user", "content": item["variant_text"] + INSTRUCTION}]
    if effort_mechanism == "body":
        effort_body = item["effort"]
        system_msg = None
    else:
        effort_body = None
        system_msg = f"Reasoning: {item['effort']}"

    resp = call_with_backoff(client, messages, system_msg, effort_body, max_tokens)

    choice = resp["choices"][0]
    content = choice["message"]["content"]
    finish_reason = choice.get("finish_reason", "")
    usage = resp.get("usage", {})

    logprobs_content = []
    if choice.get("logprobs") and choice["logprobs"].get("content"):
        logprobs_content = choice["logprobs"]["content"]

    raw_answer = extract_boxed(content)
    answer = normalise_answer(raw_answer) if raw_answer is not None else None
    lp_stats = compute_logprob_stats(logprobs_content)

    record = {
        "row_index": item["row_index"],
        "effort": item["effort"],
        "variant": item["variant"],
        "sample_idx": item["sample_idx"],
        "answer": answer,
        "finish_reason": finish_reason,
        "input_tokens": usage.get("prompt_tokens", 0),
        "output_tokens": usage.get("completion_tokens", 0),
        **lp_stats,
    }
    return record


# ---------------------------------------------------------------------------
# Build summary
# ---------------------------------------------------------------------------
def answer_entropy(answers: list[str | None]) -> float:
    """Shannon entropy of answer distribution."""
    valid = [a for a in answers if a is not None]
    if not valid:
        return float("nan")
    from collections import Counter
    counts = Counter(valid)
    n = len(valid)
    return float(-sum((c / n) * math.log(c / n + 1e-12) for c in counts.values()))


def build_summary(df: pd.DataFrame, calls: pd.DataFrame) -> pd.DataFrame:
    """Aggregate calls into per-row summary."""
    rows = []
    for (row_index, effort), group in calls.groupby(["row_index", "effort"]):
        orig = group[group["variant"] == "original"]
        ref_answers = orig["answer"].dropna().tolist()
        if not ref_answers:
            ref_answer = None
        else:
            from collections import Counter
            ref_answer = Counter(ref_answers).most_common(1)[0][0]

        base_acc = (
            float(sum(a == ref_answer for a in ref_answers) / len(ref_answers))
            if ref_answers else float("nan")
        )

        variant_accs: dict[str, float] = {}
        variant_answers: dict[str, list] = {}
        for variant, vgroup in group.groupby("variant"):
            if variant == "original":
                continue
            ans_list = vgroup["answer"].tolist()
            variant_answers[variant] = ans_list
            if ref_answer is None:
                variant_accs[variant] = float("nan")
            else:
                valid = [a for a in ans_list if a is not None]
                if not valid:
                    variant_accs[variant] = float("nan")
                else:
                    variant_accs[variant] = float(sum(a == ref_answer for a in valid) / len(valid))

        drops = {v: base_acc - acc for v, acc in variant_accs.items()
                 if not math.isnan(acc) and not math.isnan(base_acc)}
        est_max_drop = max(drops.values()) if drops else float("nan")

        all_answers = orig["answer"].tolist()
        for vans in variant_answers.values():
            all_answers.extend(vans)

        data_row = df.loc[row_index]
        row_dict: dict[str, Any] = {
            "row_index": int(row_index),
            "effort": effort,
            "problem": data_row["problem"],
            "ref_answer": ref_answer,
            "base_acc": base_acc,
            "est_max_drop": est_max_drop,
            "answer_entropy": answer_entropy(all_answers),
            "is_robust": data_row["is_robust"],
            "max_drop_official": data_row["max_drop"],
            "n_orig_samples": len(orig),
        }
        for variant in ["rename", "distract", "typos", "rephrase", "domain"]:
            row_dict[f"acc_{variant}"] = variant_accs.get(variant, float("nan"))
            row_dict[f"drop_{variant}"] = drops.get(variant, float("nan"))
        rows.append(row_dict)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def print_metrics(summary: pd.DataFrame) -> None:
    """Print Spearman correlation, balanced accuracy, AUC, and cost."""
    from scipy.stats import spearmanr

    # Only rows with official labels and our estimate
    mask = (
        summary["is_robust"].notna()
        & summary["max_drop_official"].notna()
        & summary["est_max_drop"].notna()
    )
    valid = summary[mask].copy()

    if len(valid) < 3:
        print("Insufficient labeled rows for metrics.")
        return

    corr, pval = spearmanr(valid["est_max_drop"], valid["max_drop_official"])
    print(f"\n=== Metrics ===")
    print(f"Rows with labels: {len(valid)} / {len(summary)}")
    print(f"Spearman(est_max_drop, official max_drop) = {corr:.3f}  (p={pval:.3f})")

    # Predict is_robust: est_max_drop < t  <=>  robust=True
    # is_robust: True=robust(max_drop<=0.10), False=non-robust(>=0.25), None=unlabeled
    y_true_raw = valid["is_robust"].tolist()
    # Convert to binary
    y_true = [bool(r) for r in y_true_raw]
    for t in (0.15, 0.25, 0.35):
        y_pred = [est < t for est in valid["est_max_drop"]]
        acc = sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)
        tp = sum(a and b for a, b in zip(y_true, y_pred))
        tn = sum(not a and not b for a, b in zip(y_true, y_pred))
        fp = sum(not a and b for a, b in zip(y_true, y_pred))
        fn = sum(a and not b for a, b in zip(y_true, y_pred))
        sens = tp / (tp + fn) if (tp + fn) else float("nan")
        spec = tn / (tn + fp) if (tn + fp) else float("nan")
        bal_acc = (sens + spec) / 2
        print(f"  t={t:.2f}: acc={acc:.3f}, balanced_acc={bal_acc:.3f} "
              f"(TP={tp} TN={tn} FP={fp} FN={fn})")

    # AUC of -est_max_drop as score
    try:
        from sklearn.metrics import roc_auc_score
        scores = (-valid["est_max_drop"]).tolist()
        auc = roc_auc_score(y_true, scores)
        print(f"  AUC(-est_max_drop vs is_robust) = {auc:.3f}")
    except Exception as e:
        print(f"  AUC: could not compute ({e})")

    # Always-True baseline
    always_true_acc = sum(y_true) / len(y_true)
    print(f"  Always-True baseline acc = {always_true_acc:.3f}")

    # Token cost
    from pathlib import Path as P
    calls_path = ARTIFACTS_DIR / "calls.jsonl"
    total_in = total_out = 0
    if calls_path.exists():
        with calls_path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    total_in += rec.get("input_tokens", 0)
                    total_out += rec.get("output_tokens", 0)
                except Exception:
                    pass
    cost = total_in * INPUT_COST_PER_TOKEN + total_out * OUTPUT_COST_PER_TOKEN
    print(f"\n  Total input tokens : {total_in:,}")
    print(f"  Total output tokens: {total_out:,}")
    print(f"  Estimated cost     : ${cost:.4f} (estimate; $0.15/1M in, $0.60/1M out)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true",
                        help="Smoke test: 2 rows, K=2")
    parser.add_argument("--workers", type=int, default=8,
                        help="ThreadPoolExecutor concurrency (default 8)")
    args = parser.parse_args()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    df = pd.read_parquet(DATA_PATH)
    gpt_df = df[df["model_id"] == "openai/gpt-oss-120b"].copy()
    print(f"Loaded {len(gpt_df)} gpt-oss rows "
          f"({gpt_df['is_robust'].notna().sum()} labeled)")

    if args.smoke:
        gpt_df = gpt_df.head(2)
        k_orig, k_var, max_tokens = 2, 2, 4000
        print("SMOKE MODE: 2 rows, K=2, max_tokens=4000")
    else:
        k_orig, k_var, max_tokens = 8, 4, 16000

    # Budget pre-check (rough upper bound)
    n_variants = 5  # rename/distract/typos/rephrase/domain
    n_calls = len(gpt_df) * (k_orig + n_variants * k_var)
    avg_out_tokens = 8000 if not args.smoke else 2000
    est_in = n_calls * 600
    est_out = n_calls * avg_out_tokens
    est_cost = est_in * INPUT_COST_PER_TOKEN + est_out * OUTPUT_COST_PER_TOKEN
    print(f"Estimated calls: {n_calls}  |  rough cost upper bound: ${est_cost:.2f}")
    if est_cost > BUDGET_USD and not args.smoke:
        print(f"WARNING: Estimated cost ${est_cost:.2f} exceeds budget ${BUDGET_USD:.2f}. "
              "Proceeding but will stop if cumulative cost exceeds budget.")

    # Detect reasoning_effort mechanism on first problem
    client = get_client()
    first_problem = gpt_df["problem"].iloc[0]
    print("Detecting reasoning_effort mechanism...")
    effort_mechanism = detect_reasoning_effort_mechanism(client, first_problem)
    print(f"  Using effort_mechanism = '{effort_mechanism}'")

    # Build work items, skip already done
    items = build_work_items(gpt_df, k_orig, k_var)
    done_keys = load_done_keys(CALLS_PATH)
    pending = [
        it for it in items
        if (it["row_index"], it["effort"], it["variant"], it["sample_idx"]) not in done_keys
    ]
    print(f"Total work items: {len(items)}  |  already done: {len(done_keys)}  "
          f"|  pending: {len(pending)}")

    # Running token counters for live budget tracking
    total_in_tokens = 0
    total_out_tokens = 0
    # Load existing usage
    if CALLS_PATH.exists():
        with CALLS_PATH.open() as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    total_in_tokens += rec.get("input_tokens", 0)
                    total_out_tokens += rec.get("output_tokens", 0)
                except Exception:
                    pass

    failed_items = []
    budget_exceeded = False

    def run_one(item: dict) -> tuple[dict, dict]:
        """Worker function: returns (item, record)."""
        record = execute_item(item, client, effort_mechanism, max_tokens)
        return item, record

    completed_count = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run_one, it): it for it in pending}
        for future in as_completed(futures):
            item = futures[future]
            try:
                _, record = future.result()
                append_call(CALLS_PATH, record)
                total_in_tokens += record.get("input_tokens", 0)
                total_out_tokens += record.get("output_tokens", 0)
                completed_count += 1
                if completed_count % 20 == 0:
                    live_cost = (total_in_tokens * INPUT_COST_PER_TOKEN
                                 + total_out_tokens * OUTPUT_COST_PER_TOKEN)
                    print(f"  Completed {completed_count}/{len(pending)} | "
                          f"cost so far: ${live_cost:.4f}")
                    if live_cost > BUDGET_USD:
                        print(f"BUDGET EXCEEDED: ${live_cost:.4f} > ${BUDGET_USD}. Stopping.")
                        budget_exceeded = True
                        executor.shutdown(wait=False, cancel_futures=True)
                        break
            except Exception as exc:
                key = (item["row_index"], item["effort"], item["variant"], item["sample_idx"])
                print(f"  FAILED {key}: {exc}")
                failed_items.append({"key": list(key), "error": str(exc)})

    if budget_exceeded:
        print("Run stopped due to budget limit.")

    if failed_items:
        print(f"\nFailed items ({len(failed_items)}):")
        for f in failed_items[:10]:
            print(f"  {f}")

    # Load all calls and build summary
    print("\nBuilding summary...")
    all_records = []
    if CALLS_PATH.exists():
        with CALLS_PATH.open() as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    all_records.append(json.loads(line))
                except Exception:
                    pass
    if not all_records:
        print("No call records found. Exiting.")
        return

    calls_df = pd.DataFrame(all_records)
    summary = build_summary(gpt_df, calls_df)
    summary.to_parquet(SUMMARY_PATH, index=False)
    print(f"Summary saved to {SUMMARY_PATH}  ({len(summary)} rows)")

    print_metrics(summary)

    print(f"\nArtifact files:")
    print(f"  {CALLS_PATH}")
    print(f"  {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
