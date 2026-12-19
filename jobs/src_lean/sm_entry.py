"""GPU job entry point: lean (single-pass) vs legacy (batched with perturbation variants) features.

For each model in LEAN_MODELS:
  * official problems: legacy problem_features() and lean read_state() on the same loaded model;
    per row: cosine per depth, max abs diff, timings, v1-artifact score / decision under both paths.
  * all training problems: lean read_state() vectors, saved in the training-feature npz format
    (key "effort|problem_id|read_last") so cd_probe/export_ridge.py can retrain on them.
Outputs are written to $LEAN_OUT (default outputs/lean) as they are produced.

Expected layout next to this file (stage it before launching):
  solution/       copy of solutions/sanjaya/{solution,features,perturb,probe_artifact}.py
  artifacts_v1/   copy of artifacts/releases/v1-20261020-2134UTC/*.joblib
  data/problems.parquet  columns model_id, reasoning_effort, problem_id, problem, official (bool)
Set LEAN_SKIP_INSTALL=1 if torch 2.12.1 is already installed.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", "/tmp/hf")
OUT = Path(os.environ.get("LEAN_OUT", "outputs/lean"))
LAYER = int(os.environ.get("LEAN_LAYER", "5"))

if __name__ == "__main__":
    if os.environ.get("LEAN_SKIP_INSTALL") != "1":  # set only for local CPU tests
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "flash-attn", "flash_attn",
                        "torchvision", "torchaudio"], check=False)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch==2.12.1",
                        "--index-url", "https://download.pytorch.org/whl/cu132"], check=False)

    import joblib
    import numpy as np
    import pandas as pd
    import torch
    from huggingface_hub import snapshot_download

    sys.path.insert(0, str(HERE / "solution"))
    import solution
    from features import problem_features, read_state
    from probe_artifact import predict_ridge_hidden

    OUT.mkdir(parents=True, exist_ok=True)
    env = {"torch": torch.__version__, "cuda": torch.version.cuda,
           "gpu": subprocess.run("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true",
                                 shell=True, capture_output=True, text=True).stdout.strip()}
    print("[lean] env", env, flush=True)
    (OUT / "env.json").write_text(json.dumps(env))

    problems = pd.read_parquet(HERE / "data" / "problems.parquet")
    models = json.loads(os.environ.get("LEAN_MODELS", json.dumps(sorted(problems.model_id.unique()))))
    art_dir = HERE / "artifacts_v1"
    summary = {}
    for model_id in models:
        safe = model_id.replace("/", "__")
        t0 = time.perf_counter()
        snapshot_download(repo_id=model_id)
        os.environ["HF_HUB_OFFLINE"] = "1"
        model, tok = solution._get_model(model_id)
        mem = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        print(f"[lean] {model_id} ready in {time.perf_counter() - t0:.0f}s; peak mem {mem:.1f} GiB", flush=True)
        sub = problems[problems.model_id == model_id]
        rows_f = (OUT / f"{safe}_compare.jsonl").open("w")
        vecs, n_cmp = {}, 0
        for r in sub.itertuples():
            t1 = time.perf_counter()
            lean = read_state(model, tok, r.problem, r.reasoning_effort)["read_last"]
            t_lean = time.perf_counter() - t1
            vecs[f"{r.reasoning_effort}|{r.problem_id}|read_last"] = lean
            if not r.official:
                continue
            t2 = time.perf_counter()
            _, legacy_v, _ = problem_features(model, tok, r.problem, r.reasoning_effort)
            t_legacy = time.perf_counter() - t2
            a, b = lean.astype(np.float32), legacy_v["read_last"].astype(np.float32)
            cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
            eff = r.reasoning_effort
            art_path = art_dir / f"{safe}__{eff}.joblib"
            art = joblib.load(art_path if art_path.is_file() else art_dir / f"{safe}.joblib")
            s_lean, p_lean = predict_ridge_hidden(art, {"read_last": lean})
            s_leg, p_leg = predict_ridge_hidden(art, {"read_last": legacy_v["read_last"]})
            row = {"model_id": model_id, "effort": eff, "problem_id": r.problem_id,
                   "cos": [round(float(c), 6) for c in cos], "max_abs_diff_l5": float(np.abs(a[LAYER] - b[LAYER]).max()),
                   "t_lean": round(t_lean, 3), "t_legacy": round(t_legacy, 3),
                   "score_lean": s_lean, "score_legacy": s_leg, "p_lean": p_lean, "p_legacy": p_leg,
                   "robust_lean": p_lean >= art["threshold"], "robust_legacy": p_leg >= art["threshold"]}
            rows_f.write(json.dumps(row) + "\n"); rows_f.flush()
            n_cmp += 1
        rows_f.close()
        (OUT / safe).mkdir(exist_ok=True)
        np.savez_compressed(OUT / safe / "vectors.npz", **vecs)
        cmp = pd.read_json(OUT / f"{safe}_compare.jsonl", lines=True)
        summary[model_id] = {
            "n_lean_vectors": len(vecs), "n_compared": n_cmp,
            "cos_l5_min": float(cmp.cos.map(lambda c: c[LAYER]).min()),
            "cos_l5_mean": float(cmp.cos.map(lambda c: c[LAYER]).mean()),
            "score_abs_diff_max": float((cmp.score_lean - cmp.score_legacy).abs().max()),
            "decision_agreement": float((cmp.robust_lean == cmp.robust_legacy).mean()),
            "t_lean_median": float(cmp.t_lean.median()), "t_legacy_median": float(cmp.t_legacy.median()),
        }
        print(f"[lean] {model_id} summary {json.dumps(summary[model_id])}", flush=True)
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
        os.environ.pop("HF_HUB_OFFLINE", None)
        # Free disk for the next model (gpt-oss needs ~65 GB).
        shutil.rmtree(Path(os.environ["HF_HOME"]) / "hub", ignore_errors=True)
    if os.environ.get("LEAN_MODEL_DIR"):  # optional extra copy (e.g. a managed-job model dir)
        shutil.copytree(OUT, os.environ["LEAN_MODEL_DIR"], dirs_exist_ok=True)
    print("[lean] done", flush=True)
