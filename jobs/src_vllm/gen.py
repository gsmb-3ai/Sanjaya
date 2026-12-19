"""Long-budget sampling with vLLM, for offline correctness/robustness labels.

Input parquet (CLI --input) needs columns problem_id, text and optionally
variant (default "original"). For each row it draws N samples with the model's
chat template and a boxed-answer instruction, and records the extracted
answer, token count and finish reason. Never used at test time.

Run: python jobs/src_vllm/gen.py <input.parquet>   (needs a GPU and vLLM)

Environment (set by your job launcher; defaults in parentheses in main()):
  GEN_MODEL, GEN_N, GEN_MAX_TOKENS, GEN_TEMPERATURE, GEN_TOP_P, GEN_OUT,
  GEN_MAX_MODEL_LEN, GEN_KV_DTYPE, GEN_CHUNK (rows per checkpoint)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

INSTRUCTION = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def last_boxed(text: str) -> str | None:
    pos = text.rfind("\\boxed{")
    if pos < 0:
        return None
    i, depth, buf = pos + len("\\boxed{"), 1, []
    while i < len(text):
        ch = text[i]
        depth += ch == "{"
        depth -= ch == "}"
        if depth == 0:
            return "".join(buf).strip()
        buf.append(ch)
        i += 1
    return None


def main() -> None:
    from vllm import LLM, SamplingParams

    model_id = os.environ["GEN_MODEL"]
    n = int(os.environ.get("GEN_N", "4"))
    max_tokens = int(os.environ.get("GEN_MAX_TOKENS", "32768"))
    out = Path(os.environ.get("GEN_OUT", "outputs/gen"))
    chunk = int(os.environ.get("GEN_CHUNK", "16"))
    out.mkdir(parents=True, exist_ok=True)
    rows = pd.read_parquet(sys.argv[1] if len(sys.argv) > 1 else "input.parquet")
    if "variant" not in rows:
        rows["variant"] = "original"
    done_path = out / "generations.jsonl"
    done = set()
    if done_path.exists():
        for line in done_path.open():
            r = json.loads(line)
            done.add((r["problem_id"], r["variant"]))
    todo = rows[[(p, v) not in done for p, v in zip(rows.problem_id, rows.variant)]]
    print(f"{model_id}: {len(rows)} rows, {len(todo)} to do, n={n}, max_tokens={max_tokens}", flush=True)
    if todo.empty:
        return

    import torch

    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        # Multi-GPU instances: shard the model so the KV cache gets all GPU memory.
        tensor_parallel_size=int(os.environ.get("GEN_TP", str(max(1, torch.cuda.device_count())))),
        max_model_len=int(os.environ.get("GEN_MAX_MODEL_LEN", str(max_tokens + 2048))),
        kv_cache_dtype=os.environ.get("GEN_KV_DTYPE", "auto"),
        gpu_memory_utilization=0.92,
        enable_prefix_caching=True,
        seed=0,
    )
    params = SamplingParams(
        n=n,
        temperature=float(os.environ.get("GEN_TEMPERATURE", "0.6")),
        top_p=float(os.environ.get("GEN_TOP_P", "0.95")),
        max_tokens=max_tokens,
        seed=0,
    )
    started = time.time()
    total_tokens = 0
    for start in range(0, len(todo), chunk):
        batch = todo.iloc[start : start + chunk]
        messages = [[{"role": "user", "content": t + INSTRUCTION}] for t in batch.text]
        t0 = time.time()
        results = llm.chat(messages, params, use_tqdm=False)
        with done_path.open("a", encoding="utf-8") as handle:
            for row, result in zip(batch.itertuples(index=False), results):
                samples = []
                for o in result.outputs:
                    total_tokens += len(o.token_ids)
                    samples.append({
                        "answer": last_boxed(o.text),
                        "n_tokens": len(o.token_ids),
                        "finish_reason": o.finish_reason,
                        "tail": o.text[-400:],
                    })
                handle.write(json.dumps({
                    "model_id": model_id, "problem_id": row.problem_id,
                    "variant": row.variant, "samples": samples,
                }) + "\n")
        dt = time.time() - t0
        print(f"  rows {start + len(batch)}/{len(todo)} chunk {dt:.0f}s "
              f"total {time.time() - started:.0f}s tok/s {total_tokens / (time.time() - started):.0f}",
              flush=True)


if __name__ == "__main__":
    main()
