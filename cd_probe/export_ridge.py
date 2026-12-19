"""Export the final v4 artifacts (decision D19): ridge on hidden states → effort → robust.

    python cd_probe/export_ridge.py --out-dir solutions/sanjaya/artifacts

Per model (and per reasoning effort for gpt-oss-120b) a ridge regression maps the
standardised `read_last` hidden state at depth index 5 to z(log reasoning tokens),
with alpha chosen by inner CV. Calibration P(robust) = sigmoid(a·score + b) is fit on
OUT-OF-FOLD scores of the official labelled rows: one (a, b) pooled over the four small
models and one pooled over gpt-oss efforts, to avoid fitting per-model calibrations on
~10 rows. Reported accuracy uses calibration fitted inside grouped CV (no peeking).
With --target-prior p the calibration offset is shifted from the training robust share to p
(prior-shift correction; Exp 22 suggests the scored set is ~50% robust vs 72–76% in training).
"""

from __future__ import annotations
import os

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(os.environ.get("SANJAYA_ROOT") or Path(__file__).resolve().parents[1])  # release root (see config.env.example)
sys.path.insert(0, str(ROOT / "cd_probe"))
from export_dmgp import load_length_labels_small, load_vectors_for_model, make_folds_by_problem  # noqa: E402

SMALL = ["Qwen/Qwen3.5-4B", "Skywork/Skywork-OR1-Math-7B", "allenai/Olmo-3-7B-Think",
         "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"]
GPTOSS = "openai/gpt-oss-120b"
VECTOR, LAYER = "read_last", 5
LENGTH_FILES = [ROOT / "artifacts/gen" / f for f in (
    "official36_scored.parquet", "stage1sky_scored.parquet", "stage1sky_pool_scored.parquet", "stage1_scored.parquet")]


def pid(problem: str) -> str:
    return hashlib.sha1(problem.encode()).hexdigest()[:16]


def official_labels() -> dict[tuple[str, str, str], float]:
    t = pd.read_parquet(ROOT / "data/train-main-v2.parquet")
    t = t[t.is_robust.notna()]
    return {(m, e, pid(p)): float(r) for m, e, p, r in zip(t.model_id, t.reasoning_effort, t.problem, t.is_robust)}


def gptoss_lengths(effort: str) -> pd.DataFrame:
    """Mean output tokens per problem; capped samples are kept at the cap (lower bound)."""
    rows = [json.loads(line) for line in open(ROOT / "artifacts/gptoss_lengths/calls.jsonl")]
    a = pd.DataFrame(rows)
    a = a[a.effort == effort].groupby("problem_id", as_index=False).output_tokens.mean()
    rc = pd.DataFrame([json.loads(line) for line in open(ROOT / "artifacts/bedrock_gptoss/calls.jsonl")])
    summ = pd.read_parquet(ROOT / "artifacts/bedrock_gptoss/summary.parquet")
    rc = rc[(rc.variant == "original") & (rc.effort == effort)].merge(
        summ[["row_index", "effort", "problem"]], on=["row_index", "effort"])
    rc["problem_id"] = rc.problem.map(pid)
    b = rc.groupby("problem_id", as_index=False).output_tokens.mean()
    both = pd.concat([a, b]).groupby("problem_id", as_index=False).output_tokens.mean()
    return both.rename(columns={"output_tokens": "mean_tokens"})


def fit_block(vectors, effort, lengths):
    """Ridge on hidden states for one (model, effort); returns OOF scores and the final fit."""
    keys = [(effort, p) for p in lengths.problem_id if (effort, p, VECTOR) in vectors]
    lengths = lengths.set_index("problem_id").loc[[p for _, p in keys]].reset_index()
    X = np.stack([vectors[(e, p, VECTOR)][LAYER] for e, p in keys])
    y = np.log(lengths.mean_tokens.to_numpy())
    y = (y - y.mean()) / y.std()
    groups = lengths.problem_id.to_numpy()
    folds = make_folds_by_problem(groups, n_splits=8, seed=0)
    alphas = np.array([1, 10, 100, 1000]) * X.shape[1]
    oof = np.zeros(len(y))
    for k in range(8):
        tr, te = folds != k, folds == k
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        oof[te] = RidgeCV(alphas=alphas).fit((X[tr] - mu) / sd, y[tr]).predict((X[te] - mu) / sd)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    final = RidgeCV(alphas=alphas).fit((X - mu) / sd, y)
    return {"problem_ids": groups, "y": y, "oof": oof, "mu": mu.astype(np.float32),
            "sd": sd.astype(np.float32), "coef": final.coef_.astype(np.float32),
            "intercept": float(final.intercept_), "alpha": float(final.alpha_)}


def calibrate(scores, labels, groups):
    """Pooled 2-parameter logistic; also CV accuracy with calibration fit inside grouped folds."""
    s, y = np.asarray(scores)[:, None], np.asarray(labels).astype(int)
    cal = LogisticRegression(C=1.0).fit(s, y)
    pred = np.zeros(len(y), dtype=bool)
    for tr, te in GroupKFold(n_splits=min(6, len(set(groups)))).split(s, y, groups):
        pred[te] = LogisticRegression(C=1.0).fit(s[tr], y[tr]).predict_proba(s[te])[:, 1] >= 0.5
    return float(cal.coef_[0, 0]), float(cal.intercept_[0]), float((pred == y.astype(bool)).mean()), int((~pred).sum())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=ROOT / "solutions/sanjaya/artifacts")
    parser.add_argument("--dry-run", action="store_true", help="report metrics, write nothing")
    parser.add_argument("--target-prior", type=float, default=None,
                        help="shift the calibration offset from the training robust share to this test prior "
                             "(prior-shift correction, e.g. 0.5 for a balanced test set)")
    parser.add_argument("--feature-dir", type=Path, action="append", default=None,
                        help="feature root(s) with <model>/vectors.npz (default: the batched training features; "
                             "e.g. artifacts/lean for single-pass features)")
    args = parser.parse_args()
    labels = official_labels()
    small_len = load_length_labels_small(LENGTH_FILES)
    feature_dirs = args.feature_dir or [ROOT / "artifacts/cd_probe", ROOT / "artifacts/cd_pool300"]
    gptoss_dirs = args.feature_dir or [ROOT / "artifacts/cd_gptoss"]

    blocks = {}
    for model_id in SMALL:
        vec = load_vectors_for_model(feature_dirs, model_id)
        blk = fit_block(vec, "default", small_len[small_len.model_id == model_id][["problem_id", "mean_tokens"]])
        blocks[(model_id, "default")] = blk
    vec = load_vectors_for_model(gptoss_dirs, GPTOSS)
    for effort in ("low", "medium", "high"):
        blocks[(GPTOSS, effort)] = fit_block(vec, effort, gptoss_lengths(effort))

    cal = {}
    for name, members in (("small", [k for k in blocks if k[0] != GPTOSS]), ("gptoss", [k for k in blocks if k[0] == GPTOSS])):
        s, y, g = [], [], []
        for model_id, effort in members:
            b = blocks[(model_id, effort)]
            for p, score in zip(b["problem_ids"], b["oof"]):
                lab = labels.get((model_id, effort, p))
                if lab is not None:
                    s.append(score); y.append(lab); g.append(p)
        a, c, cv_acc, flagged = calibrate(s, y, g)
        cal[name] = (a, c, float(np.mean(y)))
        auc = roc_auc_score(1 - np.array(y), s)
        print(f"[{name}] official rows n={len(y)} AUC(non-robust | OOF effort) {auc:.3f} | calibration a={a:.3f} b={c:.3f} | "
              f"CV accuracy {cv_acc:.3f} vs always-True {np.mean(y):.3f} | flagged non-robust {flagged}")

    for (model_id, effort), b in blocks.items():
        rho = spearmanr(b["oof"], b["y"])[0]
        a, c, prior = cal["gptoss" if model_id == GPTOSS else "small"]
        if args.target_prior is not None:  # b' = b - logit(train prior) + logit(target prior)
            c = c - np.log(prior / (1 - prior)) + np.log(args.target_prior / (1 - args.target_prior))
        art = {"kind": "ridge_hidden", "model_id": model_id, "reasoning_effort": effort,
               "vector_key": VECTOR, "layer": LAYER, "mu": b["mu"], "sd": b["sd"], "coef": b["coef"],
               "intercept": b["intercept"], "cal_a": a, "cal_b": c, "threshold": 0.5, "prior_robust": prior,
               "target_prior": args.target_prior,
               "method": "D19: ridge on read_last depth-5 hidden states -> z(log reasoning tokens); pooled logistic calibration",
               "n_train": int(len(b["y"])), "alpha": b["alpha"], "oof_spearman": float(rho)}
        safe = model_id.replace("/", "__")
        names = [f"{safe}__{effort}.joblib"] if model_id == GPTOSS else [f"{safe}.joblib"]
        if model_id == GPTOSS and effort == "medium":
            names.append(f"{safe}.joblib")  # fallback for "default" effort (gpt-oss defaults to medium)
        print(f"  {model_id:40s} {effort:7s} n={len(b['y']):3d} alpha={b['alpha']:.0f} OOF length ρ={rho:.3f} -> {names}")
        if not args.dry_run:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            for n in names:
                joblib.dump(art, args.out_dir / n)


if __name__ == "__main__":
    main()
