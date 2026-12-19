"""Relabel our own replication (Stage 2) with the official max-drop rule and test reasoning load.

Official rule: robust if the largest accuracy drop over perturbation families is <= 0.10,
non-robust if >= 0.25, unlabelled otherwise. Family accuracy = mean of that family's variants,
each scored on finished samples only (as labels/stage2_labels.py does); base accuracy as in the
Stage 2 label files (Stage 1 and Stage 2 originals pooled).

    python cd_probe/analysis_G_replication_official_rule.py

Writes paper/analyses/revision/replication_official_rule.csv and prints the paper's numbers.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

ROOT = Path(os.environ.get("SANJAYA_ROOT", Path(__file__).resolve().parents[1]))
OUT = Path(os.environ.get("SANJAYA_OUTPUT_DIR", ROOT / "paper/analyses")) / "revision"
TYPES = ["rename", "typos", "distract", "rephrase", "domain"]


def relabel(model: str) -> pd.DataFrame:
    lab = pd.read_parquet(ROOT / f"artifacts/gen/stage2_{model}_labels.parquet").set_index("problem_id")
    sc = pd.read_parquet(ROOT / f"artifacts/gen/stage2_{model}_scored.parquet")
    sc = sc[sc.variant != "original"].copy()
    sc["acc_f"] = np.where(sc.finished_rate > 0,
                           (sc.accuracy / sc.finished_rate.clip(lower=1e-9)).clip(upper=1), np.nan)
    sc["ptype"] = sc.variant.str.split("_").str[0]
    fam = sc.groupby(["problem_id", "ptype"]).acc_f.mean().unstack()
    d = lab.join(fam)
    types = [t for t in TYPES if t in d]
    d["max_drop"] = (d.base_acc.to_numpy()[:, None] - d[types].to_numpy()).max(1)
    d["official"] = np.where(d.max_drop <= 0.10, "robust", np.where(d.max_drop >= 0.25, "non-robust", "unlabelled"))
    d["model"] = model
    return d.reset_index()


def main() -> None:
    allr = pd.concat([relabel(m) for m in ["skywork", "olmo", "qwen", "deepseek"]], ignore_index=True)
    lab = allr[allr.official != "unlabelled"]
    y = lab.official == "non-robust"
    print(f"cases {len(allr)}, labelled {len(lab)}, non-robust {int(y.sum())} ({y.mean():.0%})")
    print(f"pooled AUC(z_tokens) {roc_auc_score(y, lab.z_tokens):.2f}, one-sided Mann-Whitney p "
          f"{mannwhitneyu(lab.z_tokens[y], lab.z_tokens[~y], alternative='greater').pvalue:.3f}")
    for m, g in lab.groupby("model"):
        yy = g.official == "non-robust"
        auc = roc_auc_score(yy, g.z_tokens) if 0 < yy.sum() < len(g) else float("nan")
        print(f"  {m}: non-robust {int(yy.sum())}/{len(g)}, AUC {auc:.2f}")
    OUT.mkdir(parents=True, exist_ok=True)
    allr[["model", "problem_id", "base_acc", "max_drop", "official", "is_robust", "z_tokens"]].to_csv(
        OUT / "replication_official_rule.csv", index=False)


if __name__ == "__main__":
    main()
