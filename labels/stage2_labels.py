"""Official-style robustness labels from Stage 2 generations.

    python labels/stage2_labels.py --scored artifacts/gen/stage2_scored.parquet \
        --stage1 artifacts/gen/stage1_scored.parquet --out artifacts/gen/stage2_labels.parquet

Rule (proposal paper): non-robust iff, for a majority of perturbations, the model is
correct on the original and wrong on the perturbed problem. Per perturbation we call it
"broken" when its sample accuracy is <= 0.5 while the original's accuracy (Stage 1 and
Stage 2 samples pooled) is >= 0.75. Truncated samples (finish_reason != stop) are
excluded from accuracies, not counted as wrong. Also reports the continuous drop =
base accuracy - mean perturbed accuracy, and correlates labels with Stage 1 reasoning
length (the effort → fragility hypothesis).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import roc_auc_score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scored", type=Path, required=True)
    parser.add_argument("--stage1", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    s2 = pd.read_parquet(args.scored)
    s1 = pd.read_parquet(args.stage1)
    s1 = s1[s1.variant == "original"]
    # finished-only accuracy: accuracy counts unfinished samples as wrong, so rescale.
    s2["acc_finished"] = np.where(s2.finished_rate > 0, s2.accuracy / s2.finished_rate.clip(lower=1e-9), np.nan)
    s2["acc_finished"] = s2.acc_finished.clip(upper=1.0)

    rows = []
    for (model_id, problem_id), g in s2.groupby(["model_id", "problem_id"]):
        orig = g[g.variant == "original"]
        base1 = s1[(s1.model_id == model_id) & (s1.problem_id == problem_id)]
        base = np.nanmean(list(orig.acc_finished) + list(base1.accuracy))
        pert = g[g.variant != "original"].dropna(subset=["acc_finished"])
        if pert.empty or np.isnan(base):
            continue
        broken = (pert.acc_finished <= 0.5) & (base >= 0.75)
        rows.append({
            "model_id": model_id, "problem_id": problem_id,
            "base_acc": base, "n_perturbations": len(pert),
            "n_broken": int(broken.sum()), "mean_pert_acc": pert.acc_finished.mean(),
            "drop": base - pert.acc_finished.mean(),
            "is_robust": not (broken.sum() > len(pert) / 2),
            "stage1_tokens": float(base1.mean_tokens.mean()) if len(base1) else np.nan,
        })
    out = pd.DataFrame(rows)
    out["z_tokens"] = out.groupby("model_id").stage1_tokens.transform(
        lambda x: (np.log(x) - np.log(x).mean()) / np.log(x).std())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)

    print(out.groupby("model_id").agg(n=("is_robust", "size"), robust=("is_robust", "mean"),
                                      drop=("drop", "mean")).round(3).to_string())
    nonrob = (~out.is_robust).astype(int)
    if nonrob.nunique() > 1:
        auc = roc_auc_score(nonrob, out.z_tokens)
        p = mannwhitneyu(out.z_tokens[nonrob == 1], out.z_tokens[nonrob == 0]).pvalue
        print(f"effort -> fragility (pooled): AUC {auc:.3f} p={p:.3g} n={len(out)} non-robust={nonrob.sum()}")
    rho, p = spearmanr(out.z_tokens, out["drop"])
    print(f"z(tokens) vs accuracy drop: Spearman {rho:.3f} p={p:.3g}")
    for model_id, g in out.groupby("model_id"):
        y = (~g.is_robust).astype(int)
        msg = f"AUC {roc_auc_score(y, g.z_tokens):.3f}" if y.nunique() > 1 else "one class"
        print(f"  {model_id:40s} n={len(g)} non-robust={y.sum()} {msg} "
              f"spearman(drop)={spearmanr(g.z_tokens, g['drop'])[0]:.3f}")


if __name__ == "__main__":
    main()
