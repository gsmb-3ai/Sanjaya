"""Causal test: does Sanjaya's load direction control reasoning length?

For each model: add delta * v_hat to the residual stream at the probe layer (output of block
round(0.75 L)) on the prompt tokens only (prefill), then generate normally. v = coef / sd is the
ridge direction in raw hidden-state space; delta is set so the predicted load changes by `shift`
standard units (delta = shift / |v|). Control: a random unit direction with the same delta.

Env: STEER_MODELS (json list), STEER_PROBLEMS (parquet with problem_id, problem, answer),
STEER_SHIFTS (json, default [-4,-2,0,2,4]), STEER_RANDOM_SHIFTS (default [-4,4]), STEER_K (2),
STEER_MAX_NEW (16384), STEER_BATCH (32). Output: $STEER_OUT/<model>.jsonl (default outputs/steer).
Stage artifacts/releases/v1-20261020-2134UTC/*.joblib as artifacts_v1/ next to this file.
"""

import json
import os
import re
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("STEER_OUT", "outputs/steer"))
SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def find_layers(model):
    n = model.config.get_text_config().num_hidden_layers
    for name, mod in model.named_modules():
        if name.endswith("layers") and isinstance(mod, torch.nn.ModuleList) and len(mod) == n:
            return mod
    raise RuntimeError("decoder layers not found")


def extract_boxed(text):
    i = text.rfind("\\boxed{")
    if i == -1:
        return None
    depth, start = 0, i + 6
    for j in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[start + 1:j].strip().strip("$")
    return None


def main():
    models = json.loads(os.environ["STEER_MODELS"])
    probs = pd.read_parquet(HERE / os.environ.get("STEER_PROBLEMS", "problems.parquet"))
    shifts = json.loads(os.environ.get("STEER_SHIFTS", "[-4,-2,0,2,4]"))
    rshifts = json.loads(os.environ.get("STEER_RANDOM_SHIFTS", "[-4,4]"))
    k = int(os.environ.get("STEER_K", "2"))
    max_new = int(os.environ.get("STEER_MAX_NEW", "16384"))
    batch = int(os.environ.get("STEER_BATCH", "32"))
    OUT.mkdir(parents=True, exist_ok=True)
    for model_id in models:
        safe = model_id.replace("/", "__")
        art = joblib.load(HERE / "artifacts_v1" / f"{safe}.joblib")
        tok = AutoTokenizer.from_pretrained(model_id)
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto").eval()
        n_layers = model.config.get_text_config().num_hidden_layers
        layer = max(1, round(0.75 * n_layers))  # hidden_states[layer] = output of block layer-1 (0-based)
        block = find_layers(model)[layer - 1]
        v = art["coef"].astype(np.float64) / art["sd"].astype(np.float64)
        v_norm = float(np.linalg.norm(v))
        rng = np.random.default_rng(0)
        r = rng.standard_normal(v.shape)
        dirs = {"load": v / v_norm, "random": r / np.linalg.norm(r)}
        state = {"vec": None}
        dev = next(block.parameters()).device

        def hook(_mod, _inp, out):
            if state["vec"] is None:
                return out
            hs = out[0] if isinstance(out, tuple) else out
            if hs.shape[1] > 1:  # prefill only: steer the prompt tokens, not generated ones
                hs = hs + state["vec"].to(hs.dtype)
                return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs
            return out

        block.register_forward_hook(hook)
        conds = [("load", s) for s in shifts] + [("random", s) for s in rshifts]
        out_f = OUT / f"{safe}.jsonl"
        done = set()
        if out_f.exists():
            done = {(d["problem_id"], d["direction"], d["shift"], d["k"]) for d in map(json.loads, open(out_f))}
        prompts = {p.problem_id: tok.apply_chat_template([{"role": "user", "content": p.problem + SUFFIX}],
                                                          tokenize=False, add_generation_prompt=True)
                   for p in probs.itertuples()}
        print(f"[steer] {model_id}: layer {layer}/{n_layers}, |v| {v_norm:.4f}, delta per unit shift {1 / v_norm:.3f}", flush=True)
        for direction, shift in conds:
            delta = shift / v_norm
            state["vec"] = None if shift == 0 else torch.tensor(dirs[direction] * delta, dtype=torch.float32, device=dev)
            jobs = [(p.problem_id, j) for p in probs.itertuples() for j in range(k)
                    if (p.problem_id, direction, shift, j) not in done]
            for b in range(0, len(jobs), batch):
                chunk = jobs[b:b + batch]
                enc = tok([prompts[pid] for pid, _ in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
                t0 = time.time()
                with torch.inference_mode():
                    gen = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=0.6, top_p=0.95)
                new = gen[:, enc["input_ids"].shape[1]:]
                with open(out_f, "a") as fh:
                    for (pid, j), ids in zip(chunk, new):
                        ids = ids[ids != tok.pad_token_id]
                        n_tok = int(len(ids))
                        text = tok.decode(ids, skip_special_tokens=True)
                        fh.write(json.dumps({"problem_id": pid, "direction": direction, "shift": shift, "k": j,
                                             "delta": delta, "n_tokens": n_tok, "finished": n_tok < max_new,
                                             "pred": extract_boxed(text), "tail": text[-150:]}) + "\n")
                print(f"[steer] {model_id} {direction} {shift:+} batch {b // batch}: {len(chunk)} gens in {time.time() - t0:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
