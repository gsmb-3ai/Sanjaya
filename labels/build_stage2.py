"""Build Stage 2 inputs: perturbed versions of pool problems a model already solves.

    python labels/build_stage2.py --scored artifacts/gen/stage1_scored.parquet \
        --perturbations artifacts/perturbations/pool300.jsonl \
        --per-model 40 --out-dir data/gen_inputs/stage2

For each model it keeps problems answered correctly by every Stage 1 sample (the
official label only counts problems the model solves), picks up to --per-model of
them stratified over reasoning-length quintiles (so the effort → fragility test sees
the whole range), and writes one input parquet per model with the original plus one
valid gpt-oss perturbation per type. Variant names are "<type>_<idx>".
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TYPES = ("rephrase", "rename", "domain", "distract", "typos")


def load_perturbations(path: Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    frame = pd.DataFrame(rows)
    type_col = "ptype" if "ptype" in frame else "type"
    text_col = next(c for c in ("perturbed", "perturbed_problem", "text", "output") if c in frame)
    frame = frame.rename(columns={type_col: "ptype", text_col: "text"})
    return frame[frame.valid.astype(bool)][["problem_id", "ptype", "idx", "text"]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scored", type=Path, required=True)
    parser.add_argument("--perturbations", type=Path, required=True)
    parser.add_argument("--originals", type=Path, default=Path(__file__).resolve().parents[1] / "data/gen_inputs/pool300.parquet")
    parser.add_argument("--per-model", type=int, default=40)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    scored = pd.read_parquet(args.scored)
    scored = scored[scored.variant == "original"]
    pert = load_perturbations(args.perturbations)
    originals = pd.read_parquet(args.originals).set_index("problem_id").text
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for model_id, group in scored.groupby("model_id"):
        solved = group[(group.accuracy == 1.0) & (group.finished_rate == 1.0)]
        solved = solved[solved.problem_id.isin(pert.problem_id) & solved.problem_id.isin(originals.index)]
        if solved.empty:
            print(f"{model_id}: no solved problems")
            continue
        quintile = pd.qcut(solved.mean_tokens.rank(method="first"), q=min(5, len(solved)), labels=False)
        per_bin = int(np.ceil(args.per_model / quintile.nunique()))
        picked = (solved.assign(q=quintile).groupby("q", group_keys=False)
                  .apply(lambda d: d.sample(min(per_bin, len(d)), random_state=0)))
        picked = picked.head(args.per_model)
        rows = []
        for problem_id in picked.problem_id:
            rows.append({"problem_id": problem_id, "variant": "original", "text": originals[problem_id]})
            options = pert[pert.problem_id == problem_id].sort_values("idx")
            for ptype in TYPES:
                choice = options[options.ptype == ptype].head(1)
                for rec in choice.itertuples(index=False):
                    rows.append({"problem_id": problem_id, "variant": f"{ptype}_{rec.idx}", "text": rec.text})
        out = pd.DataFrame(rows)
        path = args.out_dir / f"{model_id.replace('/', '__')}.parquet"
        out.to_parquet(path, index=False)
        print(f"{model_id}: {len(solved)} solved, picked {len(picked)} -> {len(out)} rows "
              f"(token range {picked.mean_tokens.min():.0f}-{picked.mean_tokens.max():.0f}) -> {path}")


if __name__ == "__main__":
    main()
