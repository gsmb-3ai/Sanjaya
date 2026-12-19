"""Reasoning-length labels for gpt-oss-120b via Bedrock (Stage 1 equivalent).

    python bedrock/gptoss_lengths.py --input data/gen_inputs/pool120.parquet --samples 2

For each (problem, reasoning effort, sample) it records output tokens, finish
reason and the extracted boxed answer to artifacts/gptoss_lengths/calls.jsonl
(resumable). Same prompt as the vLLM runs. Hard stop when the estimated spend
reaches --max-cost (estimate at $0.15/M input, $0.60/M output tokens).
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labels"))
from score_generations import normalize  # noqa: E402

import os  # noqa: E402

ROOT = Path(os.environ.get("SANJAYA_ROOT") or Path(__file__).resolve().parents[1])
MODEL_ID = os.environ.get("GPTOSS_MODEL_ID", "openai.gpt-oss-120b-1:0")
REGION = os.environ.get("GPTOSS_REGION") or os.environ.get("AWS_REGION") or "us-east-1"
INSTRUCTION = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
OUT = ROOT / "artifacts/gptoss_lengths/calls.jsonl"


def last_boxed(text: str | None) -> str | None:
    if not text:
        return None
    pos = text.rfind("\\boxed{")
    if pos < 0:
        return None
    i, depth, buf = pos + 7, 1, []
    while i < len(text):
        depth += text[i] == "{"
        depth -= text[i] == "}"
        if depth == 0:
            return "".join(buf).strip()
        buf.append(text[i])
        i += 1
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data/gen_inputs/pool120.parquet")
    parser.add_argument("--efforts", default="low,medium,high")
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=32000)
    parser.add_argument("--max-cost", type=float, default=8.0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    rows = pd.read_parquet(args.input)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    spent = [0.0]
    if OUT.exists():
        for line in OUT.open():
            r = json.loads(line)
            done.add((r["problem_id"], r["effort"], r["sample_idx"]))
            spent[0] += r["input_tokens"] * 0.15e-6 + r["output_tokens"] * 0.60e-6
    jobs = [(r.problem_id, r.text, e, k) for r in rows.itertuples(index=False)
            for e in args.efforts.split(",") for k in range(args.samples)
            if (r.problem_id, e, k) not in done]
    print(f"{len(jobs)} calls to do; spent so far ${spent[0]:.2f}", flush=True)
    from botocore.config import Config
    # Long high-effort generations exceed the default 60 s read timeout.
    client = boto3.client("bedrock-runtime", region_name=REGION,
                          config=Config(read_timeout=900, connect_timeout=30, retries={"max_attempts": 2}))
    lock = threading.Lock()
    stop = threading.Event()

    def call(job):
        problem_id, text, effort, k = job
        if stop.is_set():
            return
        body = {"messages": [{"role": "user", "content": text + INSTRUCTION}],
                "max_tokens": args.max_tokens, "reasoning_effort": effort, "temperature": 1.0}
        for attempt in range(6):
            try:
                resp = json.loads(client.invoke_model(modelId=MODEL_ID, body=json.dumps(body))["body"].read())
                break
            except Exception as exc:  # throttling / transient errors
                if attempt == 5:
                    print(f"  FAILED {problem_id} {effort} {k}: {exc!r}"[:200], flush=True)
                    return
                time.sleep(2 ** attempt + 1)
        choice = resp["choices"][0]
        content = choice["message"].get("content") or ""
        usage = resp.get("usage", {})
        rec = {"problem_id": problem_id, "effort": effort, "sample_idx": k,
               "finish_reason": choice.get("finish_reason"),
               "output_tokens": usage.get("completion_tokens", 0),
               "input_tokens": usage.get("prompt_tokens", 0),
               "answer": normalize(last_boxed(content.split("</reasoning>")[-1]) or last_boxed(content))}
        with lock:
            spent[0] += rec["input_tokens"] * 0.15e-6 + rec["output_tokens"] * 0.60e-6
            with OUT.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            if spent[0] > args.max_cost:
                stop.set()
                print(f"COST CAP reached (${spent[0]:.2f}); stopping", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(pool.map(call, jobs)):
            if i % 50 == 0:
                print(f"  {i}/{len(jobs)} spent ${spent[0]:.2f}", flush=True)
    print(f"done; estimated spend ${spent[0]:.2f}", flush=True)


if __name__ == "__main__":
    main()
