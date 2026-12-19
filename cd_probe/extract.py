"""Offline C+D feature extraction over all labelled problems.

Every model is run on the union of train-main-v2 and augmented-sample-math-agg
problems (robustness labels mostly transfer across models, so the classifier
can pool them). Output is label-free; labels are joined at CPU training time.

Environment:
  CD_OUT          output dir (default ./artifacts/cd_probe)
  CD_DATA_DIR     dir with train-main-v2.parquet and augmented-sample-math-agg.parquet
  CD_MODELS       comma list of model ids (default: the four small models)
  CD_MODEL_MAP    JSON {model_id: checkpoint} override (smoke tests)
  CD_EFFORTS      JSON {model_id: [efforts]} (default: efforts seen in train, else "default")
  CD_LIMIT        max problems per model (0 = all)
  CD_PROBLEMS_PATH  optional parquet with a "problem" column to use instead of train+aug

Per model it writes <out>/<slug>/features.parquet, vectors.npz, debug.jsonl and
timing.json; a model whose features.parquet exists is skipped (resume).
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import problem_features  # noqa: E402

SMALL_MODELS = [
    "Qwen/Qwen3.5-4B",
    "allenai/Olmo-3-7B-Think",
    "Skywork/Skywork-OR1-Math-7B",
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
]


def problem_id(problem: str) -> str:
    return hashlib.sha1(problem.encode()).hexdigest()[:16]


def load_problems(data_dir: Path) -> tuple[list[str], pd.DataFrame]:
    train = pd.read_parquet(data_dir / "train-main-v2.parquet")
    pool = os.environ.get("CD_PROBLEMS_PATH")
    if pool:  # explicit problem list (column "problem"), e.g. the label-generation pool
        return list(dict.fromkeys(pd.read_parquet(pool)["problem"].tolist())), train
    aug = pd.read_parquet(data_dir / "augmented-sample-math-agg.parquet")
    problems = list(dict.fromkeys(train["problem"].tolist() + aug["original_problem"].tolist()))
    return problems, train


def load_model(checkpoint: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    kwargs = {"dtype": torch.bfloat16, "device_map": "auto"} if torch.cuda.is_available() else {}
    model = AutoModelForCausalLM.from_pretrained(checkpoint, **kwargs)
    model.eval()
    return model, tokenizer


def main() -> None:
    out = Path(os.environ.get("CD_OUT", "artifacts/cd_probe"))
    data_dir = Path(os.environ.get("CD_DATA_DIR", "data"))
    models = [m for m in os.environ.get("CD_MODELS", ",".join(SMALL_MODELS)).split(",") if m]
    model_map = json.loads(os.environ.get("CD_MODEL_MAP", "{}"))
    effort_map = json.loads(os.environ.get("CD_EFFORTS", "{}"))
    limit = int(os.environ.get("CD_LIMIT", "0"))

    problems, train = load_problems(data_dir)
    if limit:
        problems = problems[:limit]
    print(f"{len(problems)} problems; models={models}", flush=True)

    for model_id in models:
        slug = model_id.replace("/", "__")
        model_out = out / slug
        if (model_out / "features.parquet").exists():
            print(f"skip {model_id}: features.parquet exists", flush=True)
            continue
        model_out.mkdir(parents=True, exist_ok=True)
        efforts = effort_map.get(model_id) or sorted(
            set(train.loc[train.model_id == model_id, "reasoning_effort"])
        ) or ["default"]
        checkpoint = model_map.get(model_id, model_id)
        t0 = time.time()
        model, tokenizer = load_model(checkpoint)
        load_s = time.time() - t0
        print(f"=== {model_id} ({checkpoint}) efforts={efforts} load={load_s:.0f}s", flush=True)

        rows, vectors, timings = [], {}, []
        with (model_out / "debug.jsonl").open("w", encoding="utf-8") as debug_file:
            for effort in efforts:
                for i, problem in enumerate(problems):
                    t1 = time.time()
                    try:
                        feats, vecs, debug = problem_features(model, tokenizer, problem, effort)
                        error = ""
                    except Exception as exc:  # keep going; record the failure
                        feats, vecs, debug, error = {}, {}, {}, repr(exc)
                        print(f"  FAILED {i}: {error}", flush=True)
                    seconds = time.time() - t1
                    pid = problem_id(problem)
                    rows.append({
                        "model_id": model_id, "checkpoint": checkpoint,
                        "reasoning_effort": effort, "problem_id": pid,
                        "problem": problem, "error": error, "seconds": seconds, **feats,
                    })
                    for name, array in vecs.items():
                        vectors[f"{effort}|{pid}|{name}"] = array
                    debug_file.write(json.dumps({"effort": effort, "problem_id": pid, **debug}) + "\n")
                    timings.append(seconds)
                    if i % 25 == 0:
                        print(f"  [{effort}] {i}/{len(problems)} {seconds:.2f}s/problem", flush=True)

        pd.DataFrame(rows).to_parquet(model_out / "features.parquet", index=False)
        np.savez_compressed(model_out / "vectors.npz", **vectors)
        (model_out / "timing.json").write_text(json.dumps({
            "load_s": load_s, "n": len(timings),
            "mean_s": float(np.mean(timings)), "max_s": float(np.max(timings)),
            "total_s": float(np.sum(timings)),
        }, indent=1))
        print(f"  done {model_id}: {len(rows)} rows, mean {np.mean(timings):.2f}s/problem", flush=True)

        del model, tokenizer
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass
        # Free disk for the next checkpoint (job volume is finite).
        hf_cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
        if os.environ.get("CD_CLEAR_HF_CACHE") == "1" and hf_cache.exists():
            shutil.rmtree(hf_cache, ignore_errors=True)


if __name__ == "__main__":
    main()
