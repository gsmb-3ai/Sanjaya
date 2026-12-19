"""Analysis F: reviewer-requested statistics for the revision (problem-clustered inference,
stronger white-box baselines, solvability and retest-noise controls, ICC, Table 2 vs Table 3).

    python cd_probe/analysis_F_revision.py            # full run (~15-25 min on 2 CPUs)
    python cd_probe/analysis_F_revision.py --quick    # reduced repeats for a smoke test

Outputs: paper/analyses/revision/{RESULTS.md, results.json}

CPU only. Reuses (imports, never modifies) export_ridge, export_dmgp, analysis_D_whitebox_ablation
and exp17_regressors. AUC convention throughout: positive class = NON-robust,
AUC = roc_auc_score(1 - robust, score), so AUC > 0.5 means "higher score -> more fragile".
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import beta as beta_dist
from scipy.stats import binom, mannwhitneyu, rankdata
from sklearn.linear_model import LogisticRegression, RidgeCV

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cd_probe"))
from export_dmgp import load_length_labels_small, load_vectors_for_model, make_folds_by_problem  # noqa: E402
from export_ridge import LENGTH_FILES, gptoss_lengths, official_labels, pid  # noqa: E402
import analysis_D_whitebox_ablation as D  # noqa: E402

SMALL = ["Qwen/Qwen3.5-4B", "Skywork/Skywork-OR1-Math-7B", "allenai/Olmo-3-7B-Think",
         "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"]
GPTOSS = "openai/gpt-oss-120b"
SHORT = {SMALL[0]: "Qwen3.5-4B", SMALL[1]: "Skywork-OR1-7B", SMALL[2]: "Olmo-3-7B",
         SMALL[3]: "DeepSeek-R1-8B", GPTOSS: "gpt-oss-120b"}
EFFORTS = ("low", "medium", "high")
VECTOR, LAYER = "read_last", 5
FEAT_SMALL = [ROOT / "artifacts/cd_probe", ROOT / "artifacts/cd_pool300"]
OUT = ROOT / "paper/analyses/revision"
WRONG_REF_PID, WRONG_REF, RIGHT_REF = "5cfc6d72f8ab9d87", "336", "42"
SEED = 20261121


# ----------------------------------------------------------------------------- helpers

def auc(y_nonrobust, score) -> float:
    """Mann-Whitney AUC with average ranks; NaN if one class is empty."""
    y = np.asarray(y_nonrobust, dtype=bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def spearman(a, b) -> float:
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


class ClusterBoot:
    """Problem-clustered bootstrap: resample problems with replacement, keep all their rows."""

    def __init__(self, groups, n_boot: int, seed: int):
        _, inv = np.unique(np.asarray(groups), return_inverse=True)
        self.rows = [np.where(inv == g)[0] for g in range(inv.max() + 1)]
        rng = np.random.default_rng(seed)
        G = len(self.rows)
        self.draws = [np.concatenate([self.rows[g] for g in rng.integers(0, G, G)]) for _ in range(n_boot)]

    def run(self, fn):
        out = np.array([fn(idx) for idx in self.draws], dtype=float)
        return out


def ci(vals, q=(2.5, 97.5)):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    return [float(x) for x in np.percentile(v, q)] if len(v) else [float("nan")] * 2


def boot_summary(vals, point):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    return {"est": float(point), "ci95": ci(v), "n_valid_draws": int(len(v)),
            "frac_draws_le_null": None}


def fit_ridge_oof(X, y, groups, n_splits=8, seed=0, alphas=None, standardise=True):
    """Same protocol as export_ridge.fit_block: problem-grouped folds, per-fold standardisation,
    RidgeCV with alphas {1,10,100,1000} x d (efficient LOO inside the training fold)."""
    folds = make_folds_by_problem(np.asarray(groups), n_splits=n_splits, seed=seed)
    if alphas is None:
        alphas = np.array([1, 10, 100, 1000]) * X.shape[1]
    oof = np.zeros(len(y))
    for k in range(n_splits):
        tr, te = folds != k, folds == k
        if te.sum() == 0:
            continue
        if standardise:
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        else:
            Xtr, Xte = X[tr], X[te]
        oof[te] = RidgeCV(alphas=alphas).fit(Xtr, y[tr]).predict(Xte)
    return oof


def zstd(v):
    v = np.asarray(v, dtype=float)
    return (v - v.mean()) / v.std(ddof=1)


def fmt(x, d=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:.{d}f}"


def fci(c, d=2):
    return f"[{fmt(c[0], d)}, {fmt(c[1], d)}]"


def pfmt(p):
    if p is None or not np.isfinite(p):
        return "n/a"
    return f"{p:.2e}" if p < 1e-3 else f"{p:.4f}"


# ----------------------------------------------------------------------------- data

def load_train():
    t = pd.read_parquet(ROOT / "data/train-main-v2.parquet")
    t["pid"] = t.problem.map(pid)
    return t


def small_base_accuracy():
    """Base accuracy on the ORIGINAL problem for small models (variant == 'original').
    Qwen/Olmo/DeepSeek from official36_scored (4 samples); Skywork from stage1sky_scored (2 samples;
    the official36 Skywork run is the degenerate fp8-KV pilot and is excluded everywhere)."""
    a = pd.read_parquet(ROOT / "artifacts/gen/official36_scored.parquet")
    a = a[(a.variant == "original") & (a.model_id != SMALL[1])]
    b = pd.read_parquet(ROOT / "artifacts/gen/stage1sky_scored.parquet")
    b = b[b.variant == "original"]
    d = pd.concat([a, b])[["model_id", "problem_id", "accuracy", "n", "finished_rate", "reference"]]
    return d.groupby(["model_id", "problem_id"], as_index=False).agg(
        base_acc=("accuracy", "mean"), n_base=("n", "sum"), finished_rate=("finished_rate", "mean"),
        reference=("reference", "first"))


def wrong_reference_check():
    """Re-grade problem 5cfc6d72 against the corrected answer 42 from the raw small-model samples."""
    out = {}
    files = list((ROOT / "artifacts/gen/official36").glob("*/checkpoints/gen/generations.jsonl")) + \
        list((ROOT / "artifacts/gen/stage1sky").glob("*/checkpoints/gen/generations.jsonl"))
    for f in files:
        run = f.parts[-5] + "/" + f.parts[-4]
        for line in open(f):
            r = json.loads(line)
            if r["problem_id"] == WRONG_REF_PID and r["variant"] == "original":
                ans = [s.get("answer") for s in r["samples"]]
                out[f"{r['model_id']} ({run})"] = {
                    "answers": ans, "acc_vs_336": float(np.mean([a == WRONG_REF for a in ans])),
                    "acc_vs_42": float(np.mean([a == RIGHT_REF for a in ans]))}
    s = pd.read_parquet(ROOT / "artifacts/bedrock_gptoss/summary.parquet")
    s["pid"] = s.problem.map(pid)
    g = s[s.pid == WRONG_REF_PID]
    out["gpt-oss-120b (bedrock summary)"] = [{"effort": e, "ref_answer_used": str(r), "base_acc": float(b)}
                                             for e, r, b in zip(g.effort, g.ref_answer, g.base_acc)]
    return out


def build_rows():
    """One row per labelled official (model, effort, problem) with measured load and base accuracy.

    z_pool  (PRIMARY, documented going forward): log(mean output tokens) standardised within model
            (within effort for gpt-oss) over ALL problems with length labels for that block, i.e. the
            same standardisation as the ridge targets (export_ridge): small models over official +
            Stage 1 pool problems (LENGTH_FILES), gpt-oss over gptoss_lengths(effort).
    z_paper (reconstruction of the submitted Table 1): small models standardised over the official
            problems only; gpt-oss standardised within effort over its labelled rows only.
    """
    lab = official_labels()
    t = load_train()
    official_pids = set(t.pid)
    sl = load_length_labels_small(LENGTH_FILES)
    rows = []
    for m in SMALL:
        d = sl[sl.model_id == m].copy()
        d["z_pool"] = zstd(np.log(d.mean_tokens))
        d2 = d[d.problem_id.isin(official_pids)].copy()
        d2["z_paper"] = zstd(np.log(d2.mean_tokens))
        d = d.merge(d2[["problem_id", "z_paper"]], on="problem_id", how="left")
        for r in d.itertuples():
            if (m, "default", r.problem_id) in lab:
                rows.append((m, "default", r.problem_id, r.mean_tokens, r.z_pool, r.z_paper,
                             lab[(m, "default", r.problem_id)]))
    for e in EFFORTS:
        d = gptoss_lengths(e).copy()
        d["z_pool"] = zstd(np.log(d.mean_tokens))
        d = d[[(GPTOSS, e, p) in lab for p in d.problem_id]].copy()
        d["z_paper"] = zstd(np.log(d.mean_tokens))
        for r in d.itertuples():
            rows.append((GPTOSS, e, r.problem_id, r.mean_tokens, r.z_pool, r.z_paper, lab[(GPTOSS, e, r.problem_id)]))
    R = pd.DataFrame(rows, columns=["model", "effort", "pid", "mean_tokens", "z", "z_paper", "robust"])
    R["nr"] = (1 - R.robust).astype(int)
    # base accuracy
    ba = small_base_accuracy().rename(columns={"model_id": "model", "problem_id": "pid"})
    s = pd.read_parquet(ROOT / "artifacts/bedrock_gptoss/summary.parquet")
    s["pid"] = s.problem.map(pid)
    sg = s[["effort", "pid", "base_acc", "n_orig_samples", "max_drop_official"]].rename(
        columns={"n_orig_samples": "n_base"})
    R = R.merge(ba[["model", "pid", "base_acc", "n_base"]], on=["model", "pid"], how="left")
    g = R.model == GPTOSS
    Rg = R[g].drop(columns=["base_acc", "n_base"]).merge(sg, on=["effort", "pid"], how="left")
    R = pd.concat([R[~g], Rg], ignore_index=True)
    R["block"] = R.model.map(SHORT) + ":" + R.effort
    R = R.merge(t[["model_id", "reasoning_effort", "pid", "max_drop"]].rename(
        columns={"model_id": "model", "reasoning_effort": "effort"}), on=["model", "effort", "pid"], how="left")
    return R.drop(columns=["max_drop_official"]).reset_index(drop=True)


# ----------------------------------------------------------------------------- analysis 1

def analysis_1(t: pd.DataFrame, R: pd.DataFrame):
    rule = np.where(t.max_drop <= 0.10, "robust", np.where(t.max_drop >= 0.25, "non-robust", "unlabelled"))
    given = np.where(t.is_robust.isna(), "unlabelled", np.where(t.is_robust == True, "robust", "non-robust"))  # noqa: E712
    t = t.assign(rule=rule, given=given)
    per = t.groupby(["model_id", "reasoning_effort"]).agg(
        rows=("pid", "size"), labelled=("is_robust", lambda s: int(s.notna().sum())),
        unlabelled=("is_robust", lambda s: int(s.isna().sum())),
        non_robust=("given", lambda s: int((s == "non-robust").sum())),
        problems=("pid", "nunique")).reset_index()
    unl = t[t.given == "unlabelled"]
    # every labelled row in our analysis table is an official label (same key + same value)
    key = {(a, b, c): v for a, b, c, v in zip(t.model_id, t.reasoning_effort, t.pid, t.is_robust)}
    agree = all(key.get((m, e, p)) == bool(r) for m, e, p, r in zip(R.model, R.effort, R.pid, R.robust))
    return {
        "n_rows": int(len(t)), "n_labelled": int(t.is_robust.notna().sum()),
        "n_unlabelled": int(t.is_robust.isna().sum()),
        "n_problems_all": int(t.pid.nunique()), "n_problems_labelled": int(t[t.is_robust.notna()].pid.nunique()),
        "disagreements_with_rule": int((t.rule != t.given).sum()),
        "crosstab": pd.crosstab(t.given, t.rule).to_dict(),
        "per_block": per.to_dict(orient="records"),
        "unlabelled_max_drop_range": [float(unl.max_drop.min()), float(unl.max_drop.max())],
        "labelled_max_drop_robust_range": [float(t[t.given == "robust"].max_drop.min()),
                                           float(t[t.given == "robust"].max_drop.max())],
        "labelled_max_drop_nonrobust_range": [float(t[t.given == "non-robust"].max_drop.min()),
                                              float(t[t.given == "non-robust"].max_drop.max())],
        "analysis_rows": int(len(R)), "analysis_rows_match_official": bool(agree),
        "possible_cells": int(t.pid.nunique() * 7),
    }


# ----------------------------------------------------------------------------- analysis 2

def pattern_perm_index(R: pd.DataFrame):
    """Groups of problems with identical design (same set of labelled (model, effort) blocks).
    Returns a list of int matrices [n_problems_in_group, n_blocks] of row indices."""
    pat = R.groupby("pid").block.apply(lambda s: tuple(sorted(s)))
    mats = []
    for _, pids in pat.groupby(pat):
        if len(pids) < 2:
            continue
        blocks = pids.iloc[0]
        M = np.array([[R.index[(R.pid == p) & (R.block == b)][0] for b in blocks] for p in pids.index])
        mats.append(M)
    return mats, int(sum(len(m) for m in mats)), int(pat.nunique())


def cluster_perm_test(R, score_col, n_perm, seed):
    """Problem-level (cluster) permutation: whole problems are exchanged among problems with the same
    labelled-block design, carrying all their labels together (rows keep their loads). Valid under
    H0 'a problem's label vector is independent of its load vector' with problems exchangeable within
    a design stratum; it preserves the within-problem label correlation that row-level permutation
    destroys. Problems with a unique design are held fixed (conservative)."""
    mats, n_perm_problems, n_patterns = pattern_perm_index(R)
    y = R.nr.to_numpy()
    s = R[score_col].to_numpy()
    obs = auc(y, s)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for b in range(n_perm):
        yp = y.copy()
        for M in mats:
            yp[M.ravel()] = y[M[rng.permutation(len(M))].ravel()]
        null[b] = auc(yp, s)
    return {"auc": obs, "p_one_sided": float((1 + (null >= obs - 1e-12).sum()) / (1 + n_perm)),
            "null_mean": float(null.mean()), "null_95": float(np.percentile(null, 95)),
            "n_problems_exchangeable": n_perm_problems, "n_design_patterns": n_patterns}


def rowwise_block_perm_test(R, score_col, n_perm, seed):
    """Naive comparison: permute labels across rows independently within each (model, effort) block
    (ignores problem clustering; shown only to illustrate anti-conservativeness)."""
    y = R.nr.to_numpy()
    s = R[score_col].to_numpy()
    obs = auc(y, s)
    idx = [np.where(R.block == b)[0] for b in R.block.unique()]
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for b in range(n_perm):
        yp = y.copy()
        for I in idx:
            yp[I] = y[rng.permutation(I)]
        null[b] = auc(yp, s)
    return {"p_one_sided": float((1 + (null >= obs - 1e-12).sum()) / (1 + n_perm)), "null_sd": float(null.std())}


def problem_level_test(R, score_col, n_perm, seed):
    """One observation per problem: mean load over its labelled rows vs majority label
    (non-robust if > half of its rows are non-robust). Exact-valid permutation over problems."""
    P = R.groupby("pid").agg(s=(score_col, "mean"), share=("nr", "mean"))
    y = (P.share > 0.5).to_numpy().astype(int)
    s = P.s.to_numpy()
    obs = auc(y, s)
    rng = np.random.default_rng(seed)
    null = np.array([auc(rng.permutation(y), s) for _ in range(n_perm)])
    mw = mannwhitneyu(s[y == 1], s[y == 0], alternative="greater").pvalue
    return {"n_problems": int(len(P)), "n_nonrobust_problems": int(y.sum()), "auc": obs,
            "p_perm_one_sided": float((1 + (null >= obs - 1e-12).sum()) / (1 + n_perm)),
            "p_mw_one_sided": float(mw), "n_mixed_label_problems": int(((P.share > 0) & (P.share < 1)).sum())}


def auc_block(R, score_col, n_boot, seed):
    cb = ClusterBoot(R.pid, n_boot, seed)
    y, s = R.nr.to_numpy(), R[score_col].to_numpy()
    point = auc(y, s)
    vals = cb.run(lambda i: auc(y[i], s[i]))
    v = vals[np.isfinite(vals)]
    mw1 = mannwhitneyu(s[y == 1], s[y == 0], alternative="greater").pvalue if 0 < y.sum() < len(y) else np.nan
    mw2 = mannwhitneyu(s[y == 1], s[y == 0], alternative="two-sided").pvalue if 0 < y.sum() < len(y) else np.nan
    return {"n": int(len(R)), "n_nonrobust": int(y.sum()), "n_problems": int(R.pid.nunique()),
            "auc": point, "ci95_cluster": ci(v), "frac_boot_le_0.5": float((v <= 0.5).mean()),
            "mw_p_one_sided_rows": float(mw1), "mw_p_two_sided_rows": float(mw2)}


def gptoss_once(R, mode, score_col="z"):
    small = R[R.model != GPTOSS]
    g = R[R.model == GPTOSS]
    if mode == "medium":
        return pd.concat([small, g[g.effort == "medium"]], ignore_index=True)
    # average efforts per problem; label = majority over efforts (ties -> non-robust)
    agg = g.groupby("pid").agg(**{score_col: (score_col, "mean"), "nr_share": ("nr", "mean"),
                                  "base_acc": ("base_acc", "mean")}).reset_index()
    agg["nr"] = (agg.nr_share >= 0.5).astype(int)
    agg["robust"] = 1 - agg.nr
    agg["model"], agg["effort"], agg["block"] = GPTOSS, "avg", "gpt-oss-120b:avg"
    return pd.concat([small, agg.drop(columns="nr_share")], ignore_index=True)


def analysis_2(R, n_boot, n_perm):
    res = {"primary_z": "z_pool", "per_model": {}, "pooled": {}}
    for m in SMALL + [GPTOSS]:
        Rm = R[R.model == m]
        res["per_model"][SHORT[m]] = auc_block(Rm, "z", n_boot, SEED + 1)
        res["per_model"][SHORT[m]]["auc_z_paper"] = auc(Rm.nr, Rm.z_paper)
    g = R[R.model == GPTOSS]
    res["gptoss_per_effort"] = {e: {"n": int((g.effort == e).sum()), "n_nr": int(g[g.effort == e].nr.sum()),
                                    "auc": auc(g[g.effort == e].nr, g[g.effort == e].z)} for e in EFFORTS}
    variants = {"all80": R, "small43": R[R.model != GPTOSS].reset_index(drop=True),
                "gptoss_medium_only": gptoss_once(R, "medium"),
                "gptoss_effort_avg": gptoss_once(R, "avg"),
                "excl_qwen": R[R.model != SMALL[0]].reset_index(drop=True)}
    for name, V in variants.items():
        V = V.reset_index(drop=True)
        out = auc_block(V, "z", n_boot, SEED + 2)
        out["cluster_perm"] = cluster_perm_test(V, "z", n_perm, SEED + 3)
        out["problem_level"] = problem_level_test(V, "z", n_perm, SEED + 4)
        out["rowwise_block_perm"] = rowwise_block_perm_test(V, "z", n_perm, SEED + 5)
        res["pooled"][name] = out
    # the submitted Table 1 computation (reconstructed) with clustered inference
    P = auc_block(R, "z_paper", n_boot, SEED + 2)
    P["cluster_perm"] = cluster_perm_test(R, "z_paper", n_perm, SEED + 3)
    P["problem_level"] = problem_level_test(R, "z_paper", n_perm, SEED + 4)
    res["pooled_z_paper"] = P
    Rq = R[R.model != SMALL[0]]
    res["z_paper_excl_qwen"] = {"auc": auc(Rq.nr, Rq.z_paper), "n": int(len(Rq)),
                                "mw_p_two_sided": float(mannwhitneyu(Rq.z_paper[Rq.nr == 1], Rq.z_paper[Rq.nr == 0]).pvalue)}
    # alternative standardisations, for the reconciliation table
    res["reconciliation"] = reconcile(R)
    return res


def reconcile(R):
    """Pooled AUC under the standardisation choices that could have produced the submitted Table 1."""
    lab = official_labels()
    t = load_train()
    off = set(t.pid)
    sl = load_length_labels_small(LENGTH_FILES)

    def bedrock_only(e):
        rc = pd.DataFrame([json.loads(x) for x in open(ROOT / "artifacts/bedrock_gptoss/calls.jsonl")])
        s = pd.read_parquet(ROOT / "artifacts/bedrock_gptoss/summary.parquet")
        rc = rc[(rc.variant == "original") & (rc.effort == e)].merge(s[["row_index", "effort", "problem"]],
                                                                     on=["row_index", "effort"])
        rc["problem_id"] = rc.problem.map(pid)
        return rc.groupby("problem_id", as_index=False).output_tokens.mean().rename(
            columns={"output_tokens": "mean_tokens"})

    def build(small_set, go_fn, go_lab_only):
        zs, ys = [], []
        for m in SMALL:
            d = sl[sl.model_id == m]
            if small_set == "official":
                d = d[d.problem_id.isin(off)]
            z = zstd(np.log(d.mean_tokens))
            for p, zz in zip(d.problem_id, z):
                if (m, "default", p) in lab:
                    zs.append(zz); ys.append(1 - lab[(m, "default", p)])
        for e in EFFORTS:
            d = go_fn(e)
            if go_lab_only:
                d = d[[(GPTOSS, e, p) in lab for p in d.problem_id]]
            z = zstd(np.log(d.mean_tokens))
            for p, zz in zip(d.problem_id, z):
                if (GPTOSS, e, p) in lab:
                    zs.append(zz); ys.append(1 - lab[(GPTOSS, e, p)])
        zs, ys = np.array(zs), np.array(ys)
        return {"n": int(len(ys)), "auc": auc(ys, zs),
                "mw_p_one_sided": float(mannwhitneyu(zs[ys == 1], zs[ys == 0], alternative="greater").pvalue),
                "mw_p_two_sided": float(mannwhitneyu(zs[ys == 1], zs[ys == 0]).pvalue)}

    out = {}
    for sset in ("pool", "official"):
        for gname, gfn in (("gptoss_lengths", gptoss_lengths), ("bedrock_replay_only", bedrock_only)):
            for lo in (False, True):
                out[f"small_std_over_{sset}|gptoss_{gname}|gptoss_std_over_{'labelled' if lo else 'all'}"] = build(sset, gfn, lo)
    return out


# ----------------------------------------------------------------------------- analysis 3

def analysis_3(n_boot):
    labels = official_labels()
    small_len = load_length_labels_small(LENGTH_FILES)
    sb = [D.run_model_small(m, labels, small_len) for m in SMALL]
    gb = [D.run_model_gptoss(e, labels) for e in EFFORTS]
    res = {}
    for track, blocks in (("small", sb), ("gptoss", gb)):
        y = np.concatenate([b["y_len"] for b in blocks])
        grp = np.concatenate([b["groups"] for b in blocks])
        oof = {k: np.concatenate([b[f"oof_{k}"] for b in blocks]) for k in ("wb", "bba", "bbb")}
        cb = ClusterBoot(grp, n_boot, SEED + 10)
        len_res = {"n_rows": int(len(y)), "n_problems": int(len(set(grp)))}
        boots = {k: cb.run(lambda i, k=k: spearman(oof[k][i], y[i])) for k in oof}
        for k in oof:
            len_res[k] = {"rho": spearman(oof[k], y), "ci95_cluster": ci(boots[k])}
        for k in ("bba", "bbb"):
            d = boots["wb"] - boots[k]
            len_res[f"wb_minus_{k}"] = {"delta": len_res["wb"]["rho"] - len_res[k]["rho"],
                                        "ci95_cluster": ci(d), "frac_le_0": float((d[np.isfinite(d)] <= 0).mean())}
        # official rows
        ly = np.concatenate([b["lab_y"] for b in blocks])
        lg = np.concatenate([b["lab_groups"] for b in blocks])
        ls = {k: np.concatenate([np.array(b["lab_scores"][k]) for b in blocks]) for k in ("wb", "bba", "bbb")}
        nr = (1 - ly).astype(int)
        cb2 = ClusterBoot(lg, n_boot, SEED + 11)
        a_boot = {k: cb2.run(lambda i, k=k: auc(nr[i], ls[k][i])) for k in ls}
        off_res = {"n_rows": int(len(ly)), "n_problems": int(len(set(lg))), "n_nonrobust": int(nr.sum())}
        for k in ls:
            off_res[k] = {"auc": auc(nr, ls[k]), "ci95_cluster": ci(a_boot[k])}
        for k in ("bba", "bbb"):
            d = a_boot["wb"] - a_boot[k]
            off_res[f"wb_minus_{k}"] = {"delta": off_res["wb"]["auc"] - off_res[k]["auc"],
                                        "ci95_cluster": ci(d), "frac_le_0": float((d[np.isfinite(d)] <= 0).mean())}
        res[track] = {"length": len_res, "official": off_res}
    prev = json.load(open(ROOT / "paper/analyses/whitebox_ablation.json"))
    res["row_bootstrap_previous"] = {
        "small_len_wb_ci": prev["length_prediction"]["small_models_pooled"]["wb"]["ci95"],
        "small_len_wb_minus_bba_ci": prev["length_prediction"]["small_models_pooled"]["paired_wb_minus_bba"]["ci95"],
        "gptoss_len_wb_minus_bba_ci": prev["length_prediction"]["gptoss_pooled"]["paired_wb_minus_bba"]["ci95"],
        "small_auc_wb_ci": prev["official_rows_classification"]["small"]["wb"]["ci95_auc"],
        "small_auc_wb_minus_bba_ci": prev["official_rows_classification"]["small"]["paired_wb_minus_bba"]["ci95"],
        "small_auc_wb_minus_bbb_ci": prev["official_rows_classification"]["small"]["paired_wb_minus_bbb"]["ci95"],
        "gptoss_auc_wb_ci": prev["official_rows_classification"]["gptoss"]["wb"]["ci95_auc"],
    }
    return res, sb


# ----------------------------------------------------------------------------- analysis 4

def problem_texts():
    texts = {}
    for m in SMALL:
        f = D.load_features_for_model(m)
        for p, txt in zip(f.problem_id, f.problem):
            texts.setdefault(p, txt)
    return texts


def minilm_embed(texts: list[str]):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer
    path = snapshot_download("sentence-transformers/all-MiniLM-L6-v2",
                             allow_patterns=["config.json", "tokenizer*", "vocab.txt", "special_tokens_map.json",
                                             "model.safetensors"])
    tok = AutoTokenizer.from_pretrained(path)
    mdl = AutoModel.from_pretrained(path, use_safetensors=True).eval()
    torch.set_num_threads(2)
    embs = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            enc = tok(texts[i:i + 32], padding=True, truncation=True, max_length=256, return_tensors="pt")
            h = mdl(**enc).last_hidden_state
            msk = enc["attention_mask"].unsqueeze(-1).float()
            e = (h * msk).sum(1) / msk.sum(1)
            embs.append(torch.nn.functional.normalize(e, dim=1).numpy())
    return np.vstack(embs)


def tfidf_oof(texts, y, groups, n_splits=8, seed=0):
    from sklearn.feature_extraction.text import TfidfVectorizer
    folds = make_folds_by_problem(np.asarray(groups), n_splits=n_splits, seed=seed)
    oof = np.zeros(len(y))
    texts = np.asarray(texts, dtype=object)
    for k in range(n_splits):
        tr, te = folds != k, folds == k
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        Xtr = vec.fit_transform(texts[tr])
        Xte = vec.transform(texts[te])
        oof[te] = RidgeCV(alphas=np.array([0.1, 0.3, 1, 3, 10, 30])).fit(Xtr, y[tr]).predict(Xte)
    return oof


def pooled_eval(blocks, key, labels, n_boot, seed, ref_key=None):
    """Pooled small-model Spearman (all length rows) and official AUC (labelled rows) with
    problem-clustered bootstrap; optional paired difference vs ref_key."""
    y = np.concatenate([b["y"] for b in blocks])
    g = np.concatenate([b["pids"] for b in blocks])
    s = np.concatenate([b[key] for b in blocks])
    lr = [(b[key][i], 1 - labels[(b["model"], "default", p)], p) for b in blocks for i, p in enumerate(b["pids"])
          if (b["model"], "default", p) in labels]
    ls, lnr, lg = (np.array(x) for x in zip(*lr))
    out = {"rho": spearman(s, y), "auc": auc(lnr, ls), "n_len_rows": int(len(y)), "n_official": int(len(lnr))}
    cb = ClusterBoot(g, n_boot, seed)
    cb2 = ClusterBoot(lg, n_boot, seed + 1)
    rb = cb.run(lambda i: spearman(s[i], y[i]))
    ab = cb2.run(lambda i: auc(lnr[i], ls[i]))
    out["rho_ci95"], out["auc_ci95"] = ci(rb), ci(ab)
    if ref_key is not None:
        r = np.concatenate([b[ref_key] for b in blocks])
        lr2 = np.array([b[ref_key][i] for b in blocks for i, p in enumerate(b["pids"])
                        if (b["model"], "default", p) in labels])
        drb = cb.run(lambda i: spearman(r[i], y[i]) - spearman(s[i], y[i]))
        dab = cb2.run(lambda i: auc(lnr[i], lr2[i]) - auc(lnr[i], ls[i]))
        out[f"{ref_key}_minus_this"] = {
            "d_rho": spearman(r, y) - out["rho"], "d_rho_ci95": ci(drb),
            "d_auc": auc(lnr, lr2) - out["auc"], "d_auc_ci95": ci(dab),
            "frac_d_auc_le_0": float((dab[np.isfinite(dab)] <= 0).mean())}
    return out


def analysis_4(sb, n_boot, n_shuffle, quick):
    labels = official_labels()
    texts = problem_texts()
    # rebuild the small-model blocks with the hidden-state matrices (same rows/order as Analysis D)
    blocks = []
    for b in sb:
        m = b["model_id"]
        vec = load_vectors_for_model(FEAT_SMALL, m)
        pids = np.array(b["groups"])
        X = np.stack([vec[("default", p, VECTOR)][LAYER] for p in pids]).astype(np.float32)
        del vec
        blocks.append({"model": m, "pids": pids, "y": b["y_len"], "X": X, "wb": b["oof_wb"]})
    res = {"sanity_wb_reproduces_analysisD": {}}
    for blk in blocks:
        mine = fit_ridge_oof(blk["X"], blk["y"], blk["pids"])
        res["sanity_wb_reproduces_analysisD"][SHORT[blk["model"]]] = float(np.abs(mine - blk["wb"]).max())

    # (a) text baselines
    t0 = time.time()
    for blk in blocks:
        tx = [texts[p] for p in blk["pids"]]
        blk["tfidf"] = tfidf_oof(tx, blk["y"], blk["pids"])
    try:
        allp = sorted({p for blk in blocks for p in blk["pids"]})
        E = minilm_embed([texts[p] for p in allp])
        emap = dict(zip(allp, E))
        for blk in blocks:
            Xe = np.stack([emap[p] for p in blk["pids"]])
            blk["minilm"] = fit_ridge_oof(Xe, blk["y"], blk["pids"])
        res["minilm_status"] = f"ok (all-MiniLM-L6-v2, mean-pooled, {E.shape[1]}-d, {len(allp)} problems)"
    except Exception as e:  # offline etc.
        res["minilm_status"] = f"skipped: {e}"
    # combined: hidden state + MiniLM (does the hidden state add to a text embedding?)
    res["text_time_s"] = round(time.time() - t0, 1)
    base = {}
    base["wb"] = pooled_eval(blocks, "wb", labels, n_boot, SEED + 20)
    base["tfidf"] = pooled_eval(blocks, "tfidf", labels, n_boot, SEED + 20, ref_key="wb")
    if "minilm" in blocks[0]:
        base["minilm"] = pooled_eval(blocks, "minilm", labels, n_boot, SEED + 20, ref_key="wb")
    for k in ("wb", "tfidf", "minilm"):
        if k in blocks[0]:
            base[k]["per_model_rho"] = {SHORT[b["model"]]: spearman(b[k], b["y"]) for b in blocks}
    res["text_baselines"] = base

    # (b) cross-model probe on the problems shared by all four small models
    common = sorted(set.intersection(*[set(b["pids"]) for b in blocks]))
    sub = {}
    for b in blocks:
        pos = {p: i for i, p in enumerate(b["pids"])}
        ii = np.array([pos[p] for p in common])
        sub[b["model"]] = {"X": b["X"][ii], "y_raw": b["y"][ii]}
    mat_rho, mat_auc = {}, {}
    cross_blocks = []
    for B in SMALL:
        yB = zstd(sub[B]["y_raw"])
        preds = {}
        for A in SMALL:
            preds[A] = fit_ridge_oof(sub[A]["X"], yB, np.array(common))
            lab_idx = [i for i, p in enumerate(common) if (B, "default", p) in labels]
            nrB = np.array([1 - labels[(B, "default", common[i])] for i in lab_idx])
            mat_rho[f"{SHORT[A]} -> {SHORT[B]}"] = spearman(preds[A], yB)
            mat_auc[f"{SHORT[A]} -> {SHORT[B]}"] = auc(nrB, preds[A][lab_idx])
        others = np.mean([preds[A] for A in SMALL if A != B], axis=0)
        cross_blocks.append({"model": B, "pids": np.array(common), "y": yB, "own": preds[B], "others": others,
                             "best_other": max((preds[A] for A in SMALL if A != B),
                                               key=lambda v: spearman(v, yB))})
    res["cross_model"] = {
        "n_common_problems": len(common),
        "n_official_rows_in_common": int(sum((m, "default", p) in labels for m in SMALL for p in common)),
        "rho_matrix (source states -> target load)": mat_rho, "auc_matrix": mat_auc,
        "own": pooled_eval(cross_blocks, "own", labels, n_boot, SEED + 21),
        "others_mean": pooled_eval(cross_blocks, "others", labels, n_boot, SEED + 21, ref_key="own"),
    }

    # (c) shuffled-target control (permute the load target within model; refit; same folds)
    rng = np.random.default_rng(SEED + 22)
    lab_pos = [(bi, i, 1 - labels[(b["model"], "default", p)]) for bi, b in enumerate(blocks)
               for i, p in enumerate(b["pids"]) if (b["model"], "default", p) in labels]
    nr43 = np.array([x[2] for x in lab_pos])
    obs_rho = spearman(np.concatenate([b["wb"] for b in blocks]), np.concatenate([b["y"] for b in blocks]))
    obs_auc = auc(nr43, np.array([blocks[bi]["wb"][i] for bi, i, _ in lab_pos]))
    null_rho_perm, null_rho_true, null_auc = [], [], []
    t0 = time.time()
    for _ in range(n_shuffle):
        oofs, yps = [], []
        for b in blocks:
            yp = rng.permutation(b["y"])
            oofs.append(fit_ridge_oof(b["X"], yp, b["pids"]))
            yps.append(yp)
        null_rho_perm.append(spearman(np.concatenate(oofs), np.concatenate(yps)))
        null_rho_true.append(spearman(np.concatenate(oofs), np.concatenate([b["y"] for b in blocks])))
        null_auc.append(auc(nr43, np.array([oofs[bi][i] for bi, i, _ in lab_pos])))
    na, nrp = np.array(null_auc), np.array(null_rho_perm)
    res["shuffled_target"] = {
        "n_shuffles": n_shuffle, "time_s": round(time.time() - t0, 1),
        "observed_rho": obs_rho, "observed_auc": obs_auc,
        "null_rho_vs_permuted_target": {"mean": float(nrp.mean()), "sd": float(nrp.std()),
                                        "p95": float(np.percentile(nrp, 95)), "max": float(nrp.max())},
        "null_rho_vs_true_target": {"mean": float(np.mean(null_rho_true)), "p95": float(np.percentile(null_rho_true, 95))},
        "null_auc": {"mean": float(na.mean()), "sd": float(na.std()), "p95": float(np.percentile(na, 95)),
                     "p99": float(np.percentile(na, 99)), "max": float(na.max())},
        "p_rho": float((1 + (nrp >= obs_rho).sum()) / (1 + n_shuffle)),
        "p_auc": float((1 + (na >= obs_auc).sum()) / (1 + n_shuffle)),
    }
    return res, blocks


# ----------------------------------------------------------------------------- analysis 5

def logit_cluster(df, cols, n_boot, seed):
    """nonrobust ~ standardised cols; statsmodels MLE with problem-clustered SEs, and problem-clustered
    bootstrap percentile intervals (sklearn, near-unpenalised C = 1e4; separated draws are kept)."""
    import statsmodels.api as sm
    X = df[cols].to_numpy(dtype=float)
    mu, sd = X.mean(0), X.std(0)
    Xs = (X - mu) / sd
    y = df.nr.to_numpy()
    out = {"n": int(len(y)), "cols": cols, "note": "coefficients per 1 SD of each predictor"}
    try:
        fit = sm.Logit(y, sm.add_constant(Xs)).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(df.pid)[0]})
        out["mle_coef"] = dict(zip(cols, map(float, fit.params[1:])))
        out["cluster_se_p"] = dict(zip(cols, map(float, fit.pvalues[1:])))
    except Exception as e:
        out["mle_error"] = str(e)
    cb = ClusterBoot(df.pid, n_boot, seed)

    def one(i):
        if len(set(y[i])) < 2:
            return [np.nan] * len(cols)
        return LogisticRegression(C=1e4, max_iter=2000).fit(Xs[i], y[i]).coef_[0]
    B = np.array([one(i) for i in cb.draws])
    out["boot_ci95"] = {c: ci(B[:, j]) for j, c in enumerate(cols)}
    out["boot_frac_le_0"] = {c: float((B[np.isfinite(B[:, j]), j] <= 0).mean()) for j, c in enumerate(cols)}
    return out


def analysis_5(R, n_boot):
    res = {"per_model": {}, "class_means": {}}
    Rb = R[R.base_acc.notna()].reset_index(drop=True)
    res["n_rows_with_base_acc"] = int(len(Rb))
    for m in SMALL + [GPTOSS]:
        Rm = Rb[Rb.model == m].reset_index(drop=True)
        cb = ClusterBoot(Rm.pid, n_boot, SEED + 30)
        y, s = Rm.nr.to_numpy(), (1 - Rm.base_acc).to_numpy()
        v = cb.run(lambda i: auc(y[i], s[i]))
        res["per_model"][SHORT[m]] = {
            "n": int(len(Rm)), "n_nr": int(y.sum()), "auc_low_acc_predicts_nr": auc(y, s), "ci95_cluster": ci(v),
            "mean_acc_nonrobust": float(Rm.base_acc[y == 1].mean()), "mean_acc_robust": float(Rm.base_acc[y == 0].mean()),
            "n_samples_per_problem": int(Rm.n_base.median())}
    for name, V in (("all80", Rb), ("small43", Rb[Rb.model != GPTOSS]), ("gptoss37", Rb[Rb.model == GPTOSS]),
                    ("gptoss_medium_once", gptoss_once(Rb, "medium"))):
        V = V.reset_index(drop=True)
        b = auc_block(V.assign(sc=1 - V.base_acc), "sc", n_boot, SEED + 31)
        b["mean_acc_nonrobust"] = float(V.base_acc[V.nr == 1].mean())
        b["mean_acc_robust"] = float(V.base_acc[V.nr == 0].mean())
        b["frac_acc1_nonrobust"] = float((V.base_acc[V.nr == 1] == 1).mean())
        b["frac_acc1_robust"] = float((V.base_acc[V.nr == 0] == 1).mean())
        res["class_means"][name] = b
    # does load predict beyond base accuracy?
    res["logit_load_plus_acc_all80"] = logit_cluster(Rb, ["z", "base_acc"], n_boot, SEED + 32)
    res["logit_load_plus_acc_small43"] = logit_cluster(Rb[Rb.model != GPTOSS].reset_index(drop=True),
                                                        ["z", "base_acc"], n_boot, SEED + 33)
    strata = {}
    for nm, mask in (("base_acc == 1", Rb.base_acc == 1), ("base_acc < 1", Rb.base_acc < 1)):
        V = Rb[mask].reset_index(drop=True)
        strata[nm] = auc_block(V, "z", n_boot, SEED + 34) if V.nr.nunique() == 2 else {"n": int(len(V))}
    res["load_auc_within_strata"] = strata
    res["corr_load_acc_spearman"] = spearman(Rb.z, Rb.base_acc)
    return res


# ----------------------------------------------------------------------------- analysis 6

def icc_stats(Y):
    """Y: problems x raters. ICC(1) one-way random; ICC(3,1) two-way mixed consistency; ICC(3,k)."""
    n, k = Y.shape
    gm = Y.mean()
    rm, cm = Y.mean(1), Y.mean(0)
    ssr = k * ((rm - gm) ** 2).sum()
    ssc = n * ((cm - gm) ** 2).sum()
    sst = ((Y - gm) ** 2).sum()
    ssw = sst - ssr
    sse = sst - ssr - ssc
    msr, msw, mse = ssr / (n - 1), ssw / (n * (k - 1)), sse / ((n - 1) * (k - 1))
    return {"ICC1": (msr - msw) / (msr + (k - 1) * msw), "ICC3_1": (msr - mse) / (msr + (k - 1) * mse),
            "ICC3_k": (msr - mse) / msr, "eta2_problem": ssr / sst}


def icc_unbalanced(values, groups):
    """One-way random-effects ICC(1) for unbalanced groups (n0 correction) and the naive eta^2."""
    df = pd.DataFrame({"v": values, "g": groups})
    gm = df.v.mean()
    st = df.groupby("g").v.agg(["mean", "size"])
    N, a = len(df), len(st)
    ssb = (st["size"] * (st["mean"] - gm) ** 2).sum()
    ssw = ((df.v - df.g.map(st["mean"])) ** 2).sum()
    msb, msw = ssb / (a - 1), ssw / (N - a)
    n0 = (N - (st["size"] ** 2).sum() / N) / (a - 1)
    return {"ICC1": float((msb - msw) / (msb + (n0 - 1) * msw)), "eta2": float(ssb / (ssb + ssw)),
            "n_rows": int(N), "n_problems": int(a), "n_singleton_problems": int((st["size"] == 1).sum())}


def analysis_6(R, n_boot):
    sl = load_length_labels_small(LENGTH_FILES)
    tabs = {}
    for m in SMALL:
        d = sl[sl.model_id == m]
        tabs[SHORT[m]] = pd.Series(np.log(d.mean_tokens.to_numpy()), index=d.problem_id)
    gm = gptoss_lengths("medium")
    tabs["gpt-oss-120b:medium"] = pd.Series(np.log(gm.mean_tokens.to_numpy()), index=gm.problem_id)
    res = {}
    rng = np.random.default_rng(SEED + 40)
    for name, cols in (("5 models (gpt-oss medium once)", list(tabs)), ("4 small models", [SHORT[m] for m in SMALL])):
        common = sorted(set.intersection(*[set(tabs[c].index) for c in cols]))
        Y = np.column_stack([zstd(tabs[c].loc[common].to_numpy()) for c in cols])  # re-standardised on shared set
        st = icc_stats(Y)
        B = np.array([list(icc_stats(Y[rng.integers(0, len(common), len(common))]).values()) for _ in range(n_boot)])
        res[name] = {"n_problems": len(common), "raters": cols,
                     **{k: {"est": float(v), "ci95": ci(B[:, j])} for j, (k, v) in enumerate(st.items())},
                     "mean_pairwise_pearson": float(np.mean([np.corrcoef(Y[:, i], Y[:, j])[0, 1]
                                                             for i in range(len(cols)) for j in range(i + 1, len(cols))]))}
    # the paper's 76%: between-problem share (eta^2) on the 80 labelled rows, gpt-oss counted up to 3 times
    A = R.copy()
    res["labelled_rows_as_in_paper"] = {
        "z_paper (all 80 rows)": icc_unbalanced(A.z_paper, A.pid),
        "z_pool (all 80 rows)": icc_unbalanced(A.z, A.pid),
        "z_pool (small + gpt-oss medium, gpt-oss once)": icc_unbalanced(gptoss_once(A, "medium").z,
                                                                       gptoss_once(A, "medium").pid)}
    # analysis A's original z (official36 + stage1sky for small, bedrock replay for gpt-oss)
    try:
        import analysis_A_effort_difficulty as AA
        small = AA.load_small_model_lengths().assign(effort="default")
        go = AA.load_gptoss_lengths()
        L = pd.concat([small, go], ignore_index=True)
        L["zA"] = L.groupby(["model_id", "effort"]).mean_tokens.transform(lambda v: zstd(np.log(v)))
        M = A.merge(L[["model_id", "effort", "problem_id", "zA"]].rename(
            columns={"model_id": "model", "problem_id": "pid"}), on=["model", "effort", "pid"], how="left")
        res["labelled_rows_as_in_paper"]["analysis_A z (reproduces 0.761)"] = icc_unbalanced(M.zA, M.pid)
    except Exception as e:
        res["labelled_rows_as_in_paper"]["analysis_A_error"] = str(e)
    return res


# ----------------------------------------------------------------------------- analysis 7

def analysis_7(blocks, n_seeds_t2, n_seeds_t3):
    import exp17_regressors as X17
    labels = official_labels()
    args = argparse.Namespace(features=FEAT_SMALL, data=ROOT / "data", gen_dir=ROOT / "artifacts/gen",
                              lengths=[ROOT / "artifacts/gen/official36_scored.parquet",
                                       ROOT / "artifacts/gen/stage1sky_scored.parquet",
                                       ROOT / "artifacts/gen/stage1_scored.parquet"])
    feats_len, y, groups, _, rob_df = X17._build_dataset(args)
    pool120 = set(pd.read_parquet(ROOT / "data/gen_inputs/pool120.parquet").problem_id)
    st = set()
    for p in args.lengths:
        if "stage1" in p.name:
            st |= set(pd.read_parquet(p).problem_id)
    sp = sorted(st & pool120)
    test = set(np.random.default_rng(17).choice(sp, size=len(sp) // 2, replace=False).tolist())
    tr = np.array([g not in test for g in groups])
    ftr, ytr, gtr = feats_len[tr].reset_index(drop=True), y[tr], groups[tr]
    uniq = np.unique(gtr)

    def exp17_folds(seed, second_call=True):
        r = np.random.default_rng(seed)
        perm = r.permutation(uniq)
        if second_call:  # exp17_regressors.run_final calls rng.permutation twice; the 2nd defines the folds
            perm = r.permutation(uniq)
        fo = {g: i % 5 for i, g in enumerate(perm)}
        return np.array([fo[g] for g in gtr])

    res = {"n_train_rows": int(len(ytr)), "n_test_rows": int((~tr).sum()),
           "train_rows_per_model": ftr.model_id.value_counts().to_dict()}
    oof = X17.run_m2(ftr, ytr, exp17_folds(0), args.features)
    res["T3_exact"] = X17.compute_auc_official(oof, ftr, rob_df)
    oof_b = X17.run_m2(ftr, ytr, exp17_folds(0, second_call=False), args.features)
    res["T3_protocol_other_fold_permutation"] = X17.compute_auc_official(oof_b, ftr, rob_df)
    t3 = []
    for s in range(1, n_seeds_t3 + 1):
        t3.append(X17.compute_auc_official(X17.run_m2(ftr, ytr, exp17_folds(s), args.features), ftr, rob_df))
    res["T3_protocol_fold_seeds"] = {"n": len(t3), "median": float(np.median(t3)), "min": float(np.min(t3)),
                                     "max": float(np.max(t3)), "p05_p95": ci(t3, (5, 95))}
    # Table 2 protocol: fit_block on all small-model rows, 8 folds (seed 0), RidgeCV
    lab_pos = [(bi, i, 1 - labels[(b["model"], "default", p)]) for bi, b in enumerate(blocks)
               for i, p in enumerate(b["pids"]) if (b["model"], "default", p) in labels]
    nr = np.array([x[2] for x in lab_pos])

    def t2_auc(seed, keep=None, n_splits=8):
        preds = []
        for b in blocks:
            mask = np.ones(len(b["pids"]), bool) if keep is None else np.array([keep(b["model"], p) for p in b["pids"]])
            o = np.full(len(mask), np.nan)
            o[mask] = fit_ridge_oof(b["X"][mask], zstd(b["y"][mask]), b["pids"][mask], n_splits=n_splits, seed=seed)
            preds.append(o)
        s = np.array([preds[bi][i] for bi, i, _ in lab_pos])
        ok = np.isfinite(s)
        return auc(nr[ok], s[ok])
    res["T2_exact"] = t2_auc(0)
    vals = [t2_auc(s) for s in range(1, n_seeds_t2 + 1)]
    res["T2_protocol_fold_seeds"] = {"n": len(vals), "median": float(np.median(vals)), "min": float(np.min(vals)),
                                     "max": float(np.max(vals)), "p05_p95": ci(vals, (5, 95))}
    train_keys = set(zip(ftr.model_id, ftr.problem_id))
    res["T2_estimator_on_T3_training_rows_8fold"] = t2_auc(0, keep=lambda m, p: (m, p) in train_keys)
    res["T2_estimator_on_T3_training_rows_5fold"] = t2_auc(0, keep=lambda m, p: (m, p) in train_keys, n_splits=5)
    res["T2_rows_per_model"] = {SHORT[b["model"]]: int(len(b["pids"])) for b in blocks}
    return res


# ----------------------------------------------------------------------------- analysis 8

def public_design():
    a = pd.read_parquet(ROOT / "data/augmented-sample-math-agg.parquet")

    def ntypes(s):
        try:
            v = json.loads(s)
            return len(v) if isinstance(v, list) else 1
        except Exception:
            return 1
    a["nt"] = a.permutation_type.map(ntypes)
    per_type = a.n_permuted_predictions / a.nt
    return {"n_rows": int(len(a)), "median_base_predictions": float(a.n_base_predictions.median()),
            "median_permuted_predictions_per_type": float(per_type.median()),
            "median_types": float(a.nt.median())}


def noise_probs(k, n, nb, npert, K, grid=4001):
    """P(max_drop >= 0.25) and P(max_drop <= 0.10) when ALL K 'perturbations' are identity, i.e. pure
    resampling noise. max_drop = max_k (acc_base - acc_k) with acc_base ~ Bin(nb, p)/nb and
    acc_k ~ Bin(npert, p)/npert iid. p integrated over the Jeffreys posterior Beta(k+.5, n-k+.5)
    given our own k correct out of n samples on the original problem."""
    ps = np.linspace(1e-6, 1 - 1e-6, grid)
    w = beta_dist.pdf(ps, k + 0.5, n - k + 0.5)
    w /= w.sum()
    b = np.arange(nb + 1)
    pb = binom.pmf(b[None, :], nb, ps[:, None])                   # grid x (nb+1)
    thr_nr = npert * (b / nb - 0.25) + 1e-9                         # drop_k >= .25  <=> a_k <= thr
    thr_r = npert * (b / nb - 0.10) - 1e-9                          # drop_k <= .10  <=> a_k >= thr
    # P(a_k > thr_nr) = 1 - cdf(floor(thr_nr)); P(a_k >= thr_r) = 1 - cdf(ceil(thr_r) - 1)
    lt_nr = 1 - binom.cdf(np.floor(thr_nr)[None, :], npert, ps[:, None])
    ge_r = 1 - binom.cdf(np.ceil(thr_r)[None, :] - 1, npert, ps[:, None])
    p_nr = (pb * (1 - lt_nr ** K)).sum(1)
    p_r = (pb * ge_r ** K).sum(1)
    P_nr, P_r = float((w * p_nr).sum()), float((w * p_r).sum())
    return P_nr, P_r, P_nr / (P_nr + P_r)


def analysis_8(R, n_boot):
    pub = public_design()
    designs = {"D1 reviewer: 2 base + 2 per type, 5 types": (2, 2, 5),
               f"D2 public-sample medians: {int(pub['median_base_predictions'])} base + "
               f"{int(pub['median_permuted_predictions_per_type'])} per type, 5 types":
                   (int(pub["median_base_predictions"]), int(pub["median_permuted_predictions_per_type"]), 5)}
    Rb = R[R.base_acc.notna()].reset_index(drop=True)
    k = np.round(Rb.base_acc * Rb.n_base).astype(int).to_numpy()
    n = Rb.n_base.astype(int).to_numpy()
    res = {"public_design": pub, "designs": {}}
    for name, (nb, npert, K) in designs.items():
        cache = {}
        q = []
        for ki, ni in zip(k, n):
            if (ki, ni) not in cache:
                cache[(ki, ni)] = noise_probs(ki, ni, nb, npert, K)
            q.append(cache[(ki, ni)][2])
        q = np.clip(np.array(q), 1e-6, 1 - 1e-6)
        V = Rb.assign(q=q, logit_q=logit(q))
        out = {"n": int(len(V)),
               "q_mean_nonrobust": float(V.q[V.nr == 1].mean()), "q_mean_robust": float(V.q[V.nr == 0].mean()),
               "expected_nr_labels_from_noise": float(V.q.sum()), "observed_nr_labels": int(V.nr.sum()),
               "auc_q_predicts_nr": auc_block(V, "q", n_boot, SEED + 50),
               "table_q_by_k_n": {f"{a}/{b}": round(v[2], 4) for (a, b), v in sorted(cache.items())}}
        med = float(np.median(V.q))
        low = V[V.q <= med].reset_index(drop=True)
        out["low_noise_subset_threshold_q"] = med
        out["load_auc_low_noise_subset"] = auc_block(low, "z", n_boot, SEED + 51) if low.nr.nunique() == 2 else {"n": int(len(low))}
        out["logit_load_plus_logit_q"] = logit_cluster(V, ["z", "logit_q"], n_boot, SEED + 52)
        res["designs"][name] = out
    return res


# ----------------------------------------------------------------------------- report

def write_md(r, path):
    L = []
    w = L.append
    a1, a2, a3, a4, a5, a6, a7, a8 = (r[f"analysis_{i}"] for i in range(1, 9))
    w("# Revision analyses (reviewer requests)\n")
    w(f"Generated by `cd_probe/analysis_F_revision.py` ({r['meta']['mode']} mode; bootstrap draws = "
      f"{r['meta']['n_boot']}, permutations = {r['meta']['n_perm']}, shuffled-target refits = "
      f"{r['meta']['n_shuffle']}; runtime {r['meta']['runtime_min']:.1f} min on CPU). All numbers are in "
      "`results.json`. AUC convention: positive class = non-robust; AUC > 0.5 means a higher score goes "
      "with fragility. 'Clustered' = problem-clustered bootstrap (resample problems with replacement and keep all "
      "their rows), percentile 95% intervals.\n")
    w("**Load definition used from here on (z_pool):** log(mean output tokens on the original problem), "
      "standardised within model (within effort for gpt-oss) over all problems with length labels for that "
      "model, i.e. the same standardisation as the ridge targets. Per-model AUCs do not depend on this choice; "
      "only pooled numbers do (see 2.4).\n")

    # 1
    w("## 1. Label rule check\n")
    w(f"Procedure: recompute the label from `max_drop` (robust iff max_drop <= 0.10, non-robust iff >= 0.25, "
      f"unlabelled otherwise) and compare with `is_robust` on all {a1['n_rows']} rows of train-main-v2.\n")
    w(f"- Disagreements with the rule: **{a1['disagreements_with_rule']}** of {a1['n_rows']}. Labelled "
      f"{a1['n_labelled']} (robust max_drop range {fci(a1['labelled_max_drop_robust_range'])}, non-robust "
      f"{fci(a1['labelled_max_drop_nonrobust_range'])}); unlabelled {a1['n_unlabelled']}, all in the band "
      f"(max_drop {fci(a1['unlabelled_max_drop_range'])}).")
    w(f"- The {a1['analysis_rows']} rows used in all analyses are exactly the official labelled rows "
      f"(keys and values match: {a1['analysis_rows_match_official']}). They cover {a1['n_problems_labelled']} problems "
      f"(train-main-v2 has {a1['n_problems_all']} problems; {a1['n_rows']} of the {a1['possible_cells']} possible "
      "(model, effort, problem) cells are present at all, so the organisers released only a subset; why other "
      "cells are absent is not documented in the data).\n")
    w("| model | effort | rows | labelled | non-robust | unlabelled |\n|---|---|---|---|---|---|")
    for p in a1["per_block"]:
        w(f"| {SHORT[p['model_id']]} | {p['reasoning_effort']} | {p['rows']} | {p['labelled']} | {p['non_robust']} | {p['unlabelled']} |")
    w("\nConclusion: `is_robust` is exactly the official max-drop rule; the 80 rows are official labels, "
      "the 14 missing ones lie in the 0.10-0.25 band.\n")

    # 2
    w("## 2. Problem-clustered inference for Table 1\n")
    w("Procedure: per-model and pooled AUC of z_pool; 95% intervals from a problem-clustered bootstrap. "
      "Pooled p-values from (i) a **cluster permutation**: problems that share the same design (the same set of "
      "labelled model/effort blocks) swap their whole label vectors, rows keep their loads. Under H0 (a problem's labels are "
      "independent of its loads; problems exchangeable within a design stratum) this is exact, and because labels "
      "move as whole problems it keeps the 94% cross-model label agreement that row-level permutation destroys; "
      "problems with a unique design stay fixed, which makes it conservative. (ii) A **problem-level test**: one point per problem "
      "(mean load over its rows vs majority label), permutation over problems. Row-level Mann-Whitney and "
      "within-block row permutations are shown for comparison only; they treat rows as independent.\n")
    w("### 2.1 Per model\n")
    w("| model | rows | non-robust | problems | AUC | clustered 95% CI |\n|---|---|---|---|---|---|")
    for m, v in a2["per_model"].items():
        w(f"| {m} | {v['n']} | {v['n_nonrobust']} | {v['n_problems']} | {fmt(v['auc'])} | {fci(v['ci95_cluster'])} |")
    ge = a2["gptoss_per_effort"]
    w("\ngpt-oss per effort: " + "; ".join(f"{e} {fmt(v['auc'])} (n = {v['n']}, {v['n_nr']} NR)" for e, v in ge.items()) + "\n")
    w("### 2.2 Pooled\n")
    w("| set | rows | NR | problems | AUC | clustered 95% CI | cluster-perm p (1-sided) | problem-level AUC (n problems) | problem-level perm p | row MW p (1-sided) | row within-block perm p |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    names = {"all80": "all 80 rows (gpt-oss x3 efforts)", "small43": "small models only",
             "gptoss_medium_only": "gpt-oss once: medium only", "gptoss_effort_avg": "gpt-oss once: efforts averaged",
             "excl_qwen": "excluding Qwen (hypothesis model)"}
    for k, v in a2["pooled"].items():
        cp, pl, rw = v["cluster_perm"], v["problem_level"], v["rowwise_block_perm"]
        w(f"| {names[k]} | {v['n']} | {v['n_nonrobust']} | {v['n_problems']} | {fmt(v['auc'])} | {fci(v['ci95_cluster'])} | "
          f"{pfmt(cp['p_one_sided'])} | {fmt(pl['auc'])} ({pl['n_problems']}, {pl['n_nonrobust_problems']} NR) | "
          f"{pfmt(pl['p_perm_one_sided'])} | {pfmt(v['mw_p_one_sided_rows'])} | {pfmt(rw['p_one_sided'])} |")
    cp = a2["pooled"]["all80"]["cluster_perm"]
    w(f"\nCluster permutation: {cp['n_problems_exchangeable']} of 33 problems sit in design strata with >= 2 "
      f"problems and are exchanged; the rest are fixed. The minimum attainable p is 1/(1+{r['meta']['n_perm']}).\n")
    w("### 2.3 What the submitted Table 1 computed (reconciliation)\n")
    zp = a2["pooled_z_paper"]
    rec = a2["reconciliation"]
    w("Per-model AUCs are invariant to standardisation within a model. The submitted numbers are reproduced "
      "exactly by: small models standardised over the 36 official problems only, gpt-oss standardised within effort over its 37 "
      f"labelled rows only, and a **two-sided** row-level Mann-Whitney p: pooled AUC {fmt(zp['auc'], 4)}, "
      f"two-sided p = {pfmt(zp['mw_p_two_sided_rows'])} (one-sided {pfmt(zp['mw_p_one_sided_rows'])}); gpt-oss "
      f"AUC = {fmt(a2['per_model']['gpt-oss-120b']['auc_z_paper'], 4)}; excluding Qwen AUC {fmt(a2['z_paper_excl_qwen']['auc'], 4)}, "
      f"two-sided p = {pfmt(a2['z_paper_excl_qwen']['mw_p_two_sided'])} (paper: 0.77, 8e-4). Skywork's AUC is "
      f"{fmt(a2['per_model']['Skywork-OR1-7B']['auc'], 4)} = 22/27, which rounds to **0.81, not 0.82** as printed. "
      f"The slide-data CSV (paper/slides/fig_data_load_labels.csv) is z_pool exactly (pooled {fmt(a2['pooled']['all80']['auc'], 4)}; "
      f"gpt-oss {fmt(a2['per_model']['gpt-oss-120b']['auc'], 4)} because gpt-oss is standardised over all its length-label problems).\n")
    w(f"Clustered inference for the submitted computation (z_paper): AUC {fmt(zp['auc'])}, clustered CI "
      f"{fci(zp['ci95_cluster'])}, cluster-perm p = {pfmt(zp['cluster_perm']['p_one_sided'])}, problem-level AUC "
      f"{fmt(zp['problem_level']['auc'])} (perm p = {pfmt(zp['problem_level']['p_perm_one_sided'])}).\n")
    w("| small models standardised over | gpt-oss lengths | gpt-oss standardised over | pooled AUC | MW p one-sided | MW p two-sided |\n|---|---|---|---|---|---|")
    for k, v in rec.items():
        s_, g_, l_ = k.split("|")
        w(f"| {s_.replace('small_std_over_', '')} | {g_.replace('gptoss_', '', 1)} | {l_.replace('gptoss_std_over_', '')} | {fmt(v['auc'], 4)} | {pfmt(v['mw_p_one_sided'])} | {pfmt(v['mw_p_two_sided'])} |")
    w("\n(`pool` = all problems with length labels; `gptoss_lengths` = Bedrock replay originals + the later "
      "gpt-oss length runs, as in export_ridge; `bedrock_replay_only` = the 15-problem-per-effort replay calls.)\n")
    a80 = a2["pooled"]["all80"]
    w(f"Conclusion: the association survives problem clustering (pooled AUC {fmt(a80['auc'], 2)} {fci(a80['ci95_cluster'])}; "
      f"cluster-permutation p = {pfmt(a80['cluster_perm']['p_one_sided'])}; problem-level p = "
      f"{pfmt(a80['problem_level']['p_perm_one_sided'])}), and with gpt-oss counted once "
      f"(medium: {fmt(a2['pooled']['gptoss_medium_only']['auc'], 2)} {fci(a2['pooled']['gptoss_medium_only']['ci95_cluster'])}). "
      "The p-values are orders of magnitude weaker than the row-level 1.4e-4, the intervals are wide, and DeepSeek's "
      "interval includes 0.5.\n")

    # 3
    w("## 3. Problem-clustered intervals for Table 2\n")
    w("Procedure: same OOF predictions as Table 2 (reusing analysis_D_whitebox_ablation exactly); "
      "Spearman over all length-label rows and AUC over official rows, with problem-clustered bootstrap and "
      "paired differences computed on the same resampled problems. WB = hidden-state ridge, BB-a = prompt length, "
      "BB-b = prompt length + 14 token-probability statistics.\n")
    w("| track | quantity | WB | BB-a | BB-b | WB - BB-a | WB - BB-b |\n|---|---|---|---|---|---|---|")
    for tr in ("small", "gptoss"):
        Lr, O = a3[tr]["length"], a3[tr]["official"]
        w(f"| {tr} ({Lr['n_rows']} rows / {Lr['n_problems']} problems) | Spearman rho | {fmt(Lr['wb']['rho'], 2)} {fci(Lr['wb']['ci95_cluster'])} | "
          f"{fmt(Lr['bba']['rho'], 2)} {fci(Lr['bba']['ci95_cluster'])} | {fmt(Lr['bbb']['rho'], 2)} {fci(Lr['bbb']['ci95_cluster'])} | "
          f"{fmt(Lr['wb_minus_bba']['delta'], 2)} {fci(Lr['wb_minus_bba']['ci95_cluster'])} | {fmt(Lr['wb_minus_bbb']['delta'], 2)} {fci(Lr['wb_minus_bbb']['ci95_cluster'])} |")
        w(f"| {tr} ({O['n_rows']} rows / {O['n_problems']} problems) | robustness AUC | {fmt(O['wb']['auc'], 2)} {fci(O['wb']['ci95_cluster'])} | "
          f"{fmt(O['bba']['auc'], 2)} {fci(O['bba']['ci95_cluster'])} | {fmt(O['bbb']['auc'], 2)} {fci(O['bbb']['ci95_cluster'])} | "
          f"{fmt(O['wb_minus_bba']['delta'], 2)} {fci(O['wb_minus_bba']['ci95_cluster'])} | {fmt(O['wb_minus_bbb']['delta'], 2)} {fci(O['wb_minus_bbb']['ci95_cluster'])} |")
    pv = a3["row_bootstrap_previous"]
    so = a3["small"]["official"]
    w(f"\nFor comparison, the submitted row-bootstrap intervals: small WB rho {fci(pv['small_len_wb_ci'])}, "
      f"small WB - BB-a rho {fci(pv['small_len_wb_minus_bba_ci'])}; small WB AUC {fci(pv['small_auc_wb_ci'])}, "
      f"small WB - BB-a AUC {fci(pv['small_auc_wb_minus_bba_ci'])}. Share of clustered draws with WB - BB-a AUC <= 0: "
      f"{fmt(so['wb_minus_bba']['frac_le_0'])}; WB - BB-b: {fmt(so['wb_minus_bbb']['frac_le_0'])}.\n")
    ok_len = a3["small"]["length"]["wb_minus_bba"]["ci95_cluster"][0] > 0
    ok_auc = so["wb_minus_bba"]["ci95_cluster"][0] > 0
    w(f"Conclusion: the hidden-state advantage for **estimating load** {'survives' if ok_len else 'does not survive'} "
      f"clustering on both tracks; the advantage in **robustness AUC** on small models "
      f"{'still excludes zero' if ok_auc else 'no longer excludes zero'} against prompt length "
      f"({fci(so['wb_minus_bba']['ci95_cluster'])}) and does not against the token-probability baseline "
      f"({fci(so['wb_minus_bbb']['ci95_cluster'])}).\n")

    # 4
    w("## 4. Stronger baselines and controls (small models)\n")
    w("Procedure: same rows, targets, 8 problem-grouped folds (seed 0) and RidgeCV protocol as `fit_block`; "
      f"pooled over the four small models ({a4['text_baselines']['wb']['n_len_rows']} length rows, "
      f"{a4['text_baselines']['wb']['n_official']} official rows); clustered bootstrap. Our refit reproduces the Table 2 "
      f"WB predictions (max abs difference {max(a4['sanity_wb_reproduces_analysisD'].values()):.1e}).\n")
    tb = a4["text_baselines"]
    w("### 4a. Text baselines on the problem text\n")
    w(f"TF-IDF: word 1-2-grams, sublinear tf, min_df = 2, vocabulary fit inside each training fold, RidgeCV. "
      f"Sentence embedding: {a4['minilm_status']}, standardised, RidgeCV (alphas x d).\n")
    w("| estimator | OOF Spearman (pooled) | robustness AUC (43 rows) | WB - this: d rho | WB - this: d AUC |\n|---|---|---|---|---|")
    for k, nm in (("wb", "Hidden state (Sanjaya)"), ("tfidf", "TF-IDF + ridge"), ("minilm", "MiniLM embedding + ridge")):
        if k not in tb:
            continue
        v = tb[k]
        d = v.get("wb_minus_this")
        w(f"| {nm} | {fmt(v['rho'], 2)} {fci(v['rho_ci95'])} | {fmt(v['auc'], 2)} {fci(v['auc_ci95'])} | "
          + (f"{fmt(d['d_rho'], 2)} {fci(d['d_rho_ci95'])} | {fmt(d['d_auc'], 2)} {fci(d['d_auc_ci95'])} |" if d else "- | - |"))
    w("\nPer-model OOF Spearman: " + "; ".join(
        f"{k}: " + ", ".join(f"{m} {fmt(x, 2)}" for m, x in tb[k]["per_model_rho"].items()) for k in tb if "per_model_rho" in tb[k]) + "\n")
    cm = a4["cross_model"]
    w("### 4b. Cross-model probe\n")
    w(f"Predict model B's load from model A's hidden states on the {cm['n_common_problems']} problems all four small "
      f"models share (B's load re-standardised on this set; {cm['n_official_rows_in_common']} official rows).\n")
    w("OOF Spearman (rows: source hidden states A; columns: target load B):\n")
    w("| A \\ B | " + " | ".join(SHORT[m] for m in SMALL) + " |\n|---|" + "---|" * 4)
    for A in SMALL:
        w(f"| {SHORT[A]} | " + " | ".join(fmt(cm['rho_matrix (source states -> target load)'][f'{SHORT[A]} -> {SHORT[B]}'], 2) for B in SMALL) + " |")
    w("\nRobustness AUC on B's official rows:\n")
    w("| A \\ B | " + " | ".join(SHORT[m] for m in SMALL) + " |\n|---|" + "---|" * 4)
    for A in SMALL:
        w(f"| {SHORT[A]} | " + " | ".join(fmt(cm['auc_matrix'][f'{SHORT[A]} -> {SHORT[B]}'], 2) for B in SMALL) + " |")
    o, ot = cm["own"], cm["others_mean"]
    d = ot["own_minus_this"]
    w(f"\nPooled: own-model states rho {fmt(o['rho'], 2)} {fci(o['rho_ci95'])}, AUC {fmt(o['auc'], 2)} {fci(o['auc_ci95'])}; "
      f"mean of the three other models' probes rho {fmt(ot['rho'], 2)} {fci(ot['rho_ci95'])}, AUC {fmt(ot['auc'], 2)} {fci(ot['auc_ci95'])}; "
      f"own - others: d rho {fmt(d['d_rho'], 3)} {fci(d['d_rho_ci95'], 3)}, d AUC {fmt(d['d_auc'], 3)} {fci(d['d_auc_ci95'], 3)}.\n")
    sh = a4["shuffled_target"]
    w("### 4c. Shuffled-target control\n")
    w(f"Permute the load target within each model ({sh['n_shuffles']} times), refit the same OOF ridge, and score "
      "against the permuted target (capacity to fit noise out of fold) and against the true labels.\n")
    w(f"- OOF Spearman vs permuted target: null mean {fmt(sh['null_rho_vs_permuted_target']['mean'])}, 95th pct "
      f"{fmt(sh['null_rho_vs_permuted_target']['p95'])}, max {fmt(sh['null_rho_vs_permuted_target']['max'])}; observed "
      f"{fmt(sh['observed_rho'])} (p = {pfmt(sh['p_rho'])}).")
    w(f"- Official AUC of shuffled-target probes: null mean {fmt(sh['null_auc']['mean'])} (sd {fmt(sh['null_auc']['sd'])}), "
      f"95th pct {fmt(sh['null_auc']['p95'])}, 99th {fmt(sh['null_auc']['p99'])}, max {fmt(sh['null_auc']['max'])}; observed "
      f"{fmt(sh['observed_auc'])} (p = {pfmt(sh['p_auc'])}).\n")
    w("Conclusion: see the summary at the end of this section in the report to the authors: the d >> n ridge does not "
      "manufacture signal from noise (null centred near 0 / 0.5), and the text baselines quantify how much of the load is readable "
      "from the problem text alone.\n")

    # 5
    w("## 5. Solvability (base accuracy on the original problem)\n")
    w("Procedure: base accuracy from our own samples of the original problem (small: 4 samples, Skywork 2; "
      "gpt-oss: 8 Bedrock samples). Score = 1 - base accuracy (low accuracy -> non-robust); the opposite "
      "direction is 1 - AUC. Clustered bootstrap. Then logistic regression non-robust ~ load + base accuracy "
      "(both standardised; statsmodels MLE with problem-clustered SEs and problem-clustered bootstrap percentile intervals) and load "
      "AUC within base-accuracy strata.\n")
    w("| model | rows | NR | samples | mean acc NR | mean acc robust | AUC (1 - acc -> NR) | clustered 95% CI |\n|---|---|---|---|---|---|---|---|")
    for m, v in a5["per_model"].items():
        w(f"| {m} | {v['n']} | {v['n_nr']} | {v['n_samples_per_problem']} | {fmt(v['mean_acc_nonrobust'], 2)} | {fmt(v['mean_acc_robust'], 2)} | "
          f"{fmt(v['auc_low_acc_predicts_nr'], 2)} | {fci(v['ci95_cluster'])} |")
    for k, v in a5["class_means"].items():
        w(f"| pooled {k} | {v['n']} | {v['n_nonrobust']} | - | {fmt(v['mean_acc_nonrobust'], 2)} | {fmt(v['mean_acc_robust'], 2)} | "
          f"{fmt(v['auc'], 2)} | {fci(v['ci95_cluster'])} |")
    for k in ("logit_load_plus_acc_all80", "logit_load_plus_acc_small43"):
        lg = a5[k]
        w(f"\nLogistic ({k.split('_')[-1]}, n = {lg['n']}): load coef {fmt(lg.get('mle_coef', {}).get('z'), 2)} "
          f"(cluster-robust p = {pfmt(lg.get('cluster_se_p', {}).get('z'))}; bootstrap CI {fci(lg['boot_ci95']['z'])}, "
          f"share <= 0: {fmt(lg['boot_frac_le_0']['z'])}); base-acc coef {fmt(lg.get('mle_coef', {}).get('base_acc'), 2)} "
          f"(p = {pfmt(lg.get('cluster_se_p', {}).get('base_acc'))}; CI {fci(lg['boot_ci95']['base_acc'])}).")
    w("\nLoad AUC within base-accuracy strata: " + "; ".join(
        f"{k}: {fmt(v.get('auc'), 2)} {fci(v['ci95_cluster']) if 'ci95_cluster' in v else ''} (n = {v['n']}, NR = {v.get('n_nonrobust', '-')})"
        for k, v in a5["load_auc_within_strata"].items()) + f". Spearman(load, base acc) = {fmt(a5['corr_load_acc_spearman'], 2)}.\n")
    wr = r["wrong_reference"]
    w(f"Wrong reference (problem {WRONG_REF_PID}, 336 should be 42): no small model is labelled on this problem; small-model "
      "samples never answer 42 (" + "; ".join(f"{k}: {v['answers']}" for k, v in wr.items() if isinstance(v, dict)) +
      "), so their base accuracy is 0 under either reference. The gpt-oss summary already grades against "
      + ", ".join(f"{x['ref_answer_used']} ({x['effort']}, base acc {x['base_acc']})" for x in wr['gpt-oss-120b (bedrock summary)']) +
      ". Effect on the 80 labelled rows: none.\n")
    cm5 = a5["class_means"]["small43"]
    w(f"Conclusion: on the small models base accuracy is essentially uninformative (pooled AUC {fmt(cm5['auc'], 2)} {fci(cm5['ci95_cluster'])}); "
      f"on gpt-oss lower accuracy does go with fragility (AUC {fmt(a5['per_model']['gpt-oss-120b']['auc_low_acc_predicts_nr'], 2)} "
      f"{fci(a5['per_model']['gpt-oss-120b']['ci95_cluster'])}), so 'solvability is uninformative' holds for small models only.\n")

    # 6
    w("## 6. ICC of measured load\n")
    w("Procedure: log mean tokens per (model, problem), re-standardised within model on the problems shared by all "
      "raters; gpt-oss counted once (medium effort). ICC(1) = one-way random effects; ICC(3,1) = two-way mixed, consistency, "
      "single rater; ICC(3,k) = average of k raters; 5,000-draw bootstrap over problems.\n")
    w("| raters | problems | ICC(1) | ICC(3,1) | ICC(3,k) | mean pairwise r |\n|---|---|---|---|---|---|")
    for k in ("5 models (gpt-oss medium once)", "4 small models"):
        v = a6[k]
        w(f"| {k} | {v['n_problems']} | {fmt(v['ICC1']['est'], 2)} {fci(v['ICC1']['ci95'])} | {fmt(v['ICC3_1']['est'], 2)} {fci(v['ICC3_1']['ci95'])} | "
          f"{fmt(v['ICC3_k']['est'], 2)} {fci(v['ICC3_k']['ci95'])} | {fmt(v['mean_pairwise_pearson'], 2)} |")
    lr = a6["labelled_rows_as_in_paper"]
    w("\nThe paper's '76%' is the between-problem share of the sum of squares (eta^2) on the 80 labelled rows, with gpt-oss "
      "counted up to three times and 17 problems having a single row (which contribute only between-problem variance):\n")
    w("| data | rows | problems | singleton problems | eta^2 | unbalanced ICC(1) |\n|---|---|---|---|---|---|")
    for k, v in lr.items():
        if isinstance(v, dict):
            w(f"| {k} | {v['n_rows']} | {v['n_problems']} | {v['n_singleton_problems']} | {fmt(v['eta2'], 3)} | {fmt(v['ICC1'], 3)} |")
    v5 = a6["5 models (gpt-oss medium once)"]
    w(f"\nConclusion: on {v5['n_problems']} shared problems a single model's load has ICC {fmt(v5['ICC1']['est'], 2)} "
      f"{fci(v5['ICC1']['ci95'])} with the problem; the '76%' should be replaced by this ICC (eta^2 on the labelled rows is inflated "
      "by singletons and triple-counted gpt-oss).\n")

    # 7
    w("## 7. Table 2 (0.77) vs Table 3 (0.75)\n")
    w("Both are OOF robustness AUCs of the ridge on `read_last` depth-5 hidden states on the same 43 small-model rows, but "
      "the protocols differ:\n")
    w(f"- **Training rows.** Table 2 (`fit_block` / Analysis D): every small-model problem with length labels "
      f"({', '.join(f'{k} {v}' for k, v in a7['T2_rows_per_model'].items())}; 620 rows, including Skywork's pool problems "
      f"from stage1sky_pool_scored). Table 3 (Exp 17 `run_final`): the 60 held-out pool problems are removed and Skywork's pool "
      f"file is not loaded, leaving {a7['n_train_rows']} rows ({', '.join(f'{SHORT.get(k, k)} {v}' for k, v in a7['train_rows_per_model'].items())}).")
    w("- **Folds.** Table 2: 8 folds from `make_folds_by_problem(seed 0)`. Table 3: 5 folds from `default_rng(0)`; the "
      "fold map comes from the second of two `permutation` calls in `run_final`.")
    w("- **Alpha and scaling.** Table 2: per-fold standardisation and RidgeCV (efficient leave-one-out MSE) over {1,10,100,1000} x d. "
      "Table 3: hidden states standardised once over all training rows (unsupervised, includes the test fold) and alpha "
      "chosen by inner 3-fold KFold maximising Spearman. Table 3's z target is standardised over all rows, including the held-out half.\n")
    w(f"Reproduction: Table 3 exact {fmt(a7['T3_exact'], 4)} (JSON: 0.7473); Table 2 exact {fmt(a7['T2_exact'], 4)}. "
      f"The same Table-3 protocol with the *first* permutation as fold map gives {fmt(a7['T3_protocol_other_fold_permutation'], 3)}; "
      f"over {a7['T3_protocol_fold_seeds']['n']} other fold seeds the median is {fmt(a7['T3_protocol_fold_seeds']['median'], 3)} "
      f"(range {fmt(a7['T3_protocol_fold_seeds']['min'], 3)}-{fmt(a7['T3_protocol_fold_seeds']['max'], 3)}). The Table-2 protocol "
      f"over {a7['T2_protocol_fold_seeds']['n']} fold seeds: median {fmt(a7['T2_protocol_fold_seeds']['median'], 3)} "
      f"(5-95%: {fci(a7['T2_protocol_fold_seeds']['p05_p95'], 3)}, range {fmt(a7['T2_protocol_fold_seeds']['min'], 3)}-"
      f"{fmt(a7['T2_protocol_fold_seeds']['max'], 3)}). Table-2 estimator restricted to Table-3 training rows: "
      f"{fmt(a7['T2_estimator_on_T3_training_rows_8fold'], 3)} (8 folds), {fmt(a7['T2_estimator_on_T3_training_rows_5fold'], 3)} (5 folds).\n")
    w("Conclusion: the 0.77 vs 0.75 gap is within the fold-assignment noise of either protocol; the 43-row OOF AUC "
      "moves by several hundredths with the fold seed alone, so neither figure should be quoted to two decimals "
      "without that caveat.\n")

    # 8
    w("## 8. Retest-noise control from base accuracy\n")
    pub = a8["public_design"]
    w("Procedure: we cannot see the official perturbations, so for each labelled row we compute the probability q that "
      "pure resampling of the *unperturbed* problem (all perturbations are the identity) yields a non-robust label. "
      "max_drop = max over K perturbation types of (base accuracy - perturbed accuracy); base and each type are binomial "
      "samples at the same true accuracy p; p is integrated over the Jeffreys posterior given our own k/n correct "
      "samples. q = P(max_drop >= 0.25) / [P(max_drop >= 0.25) + P(max_drop <= 0.10)], i.e. conditional on the row being "
      "labelled. The official sample counts are not documented for train-main-v2; we use the reviewer's two-sample "
      f"design and the medians of the public augmented sample ({pub['median_base_predictions']:.0f} base predictions, "
      f"{pub['median_permuted_predictions_per_type']:.0f} per perturbation type). K = 5 types in both. Assumptions: "
      "independent samples, our base accuracy transfers to the organisers' setup (it may not: different budget and harness).\n")
    w("| design | mean q (NR rows) | mean q (robust rows) | expected NR from noise / observed | AUC of q | load AUC, low-noise half | load coef (+ logit q) |\n|---|---|---|---|---|---|---|")
    for k, v in a8["designs"].items():
        lo = v["load_auc_low_noise_subset"]
        lg = v["logit_load_plus_logit_q"]
        w(f"| {k} | {fmt(v['q_mean_nonrobust'], 3)} | {fmt(v['q_mean_robust'], 3)} | {fmt(v['expected_nr_labels_from_noise'], 1)} / {v['observed_nr_labels']} | "
          f"{fmt(v['auc_q_predicts_nr']['auc'], 2)} {fci(v['auc_q_predicts_nr']['ci95_cluster'])} | "
          f"{fmt(lo.get('auc'), 2)} {fci(lo['ci95_cluster']) if 'ci95_cluster' in lo else ''} (n = {lo['n']}, NR = {lo.get('n_nonrobust', '-')}) | "
          f"{fmt(lg.get('mle_coef', {}).get('z'), 2)} (p = {pfmt(lg.get('cluster_se_p', {}).get('z'))}; CI {fci(lg['boot_ci95']['z'])}) |")
    w("\nq by our own k/n on the original problem: " + " || ".join(
        f"{k.split(':')[0]}: " + ", ".join(f"{kk} -> {vv:.3f}" for kk, vv in v["table_q_by_k_n"].items())
        for k, v in a8["designs"].items()) + "\n")
    w("Conclusion: under the two-sample design, resampling noise alone would produce a sizeable share of the non-robust labels "
      "for problems the model does not always solve, but load predicts non-robustness beyond the noise-implied probability; "
      "under the public-sample design noise is negligible. See numbers above; with 80 rows these are rough.\n")
    path.write_text("\n".join(L))


# ----------------------------------------------------------------------------- main

def to_json(o):
    if isinstance(o, dict):
        return {str(k): to_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_json(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return to_json(o.tolist())
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="reduced repeats (smoke test)")
    args = ap.parse_args()
    n_boot = 300 if args.quick else 5000
    n_perm = 500 if args.quick else 5000
    n_shuffle = 20 if args.quick else 200
    n_seeds_t2, n_seeds_t3 = (5, 2) if args.quick else (50, 20)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    t = load_train()
    R = build_rows()
    res = {"meta": {"mode": "quick" if args.quick else "full", "n_boot": n_boot, "n_perm": n_perm,
                    "n_shuffle": n_shuffle, "seed": SEED}}

    def step(name, fn):
        ts = time.time()
        print(f"[{time.time() - t0:7.1f}s] {name} ...", flush=True)
        out = fn()
        print(f"[{time.time() - t0:7.1f}s] {name} done ({time.time() - ts:.1f}s)", flush=True)
        return out

    res["analysis_1"] = step("1 label rule", lambda: analysis_1(t, R))
    res["analysis_2"] = step("2 clustered Table 1", lambda: analysis_2(R, n_boot, n_perm))
    a3, sb = step("3 clustered Table 2", lambda: analysis_3(n_boot))
    res["analysis_3"] = a3
    a4, blocks = step("4 baselines/controls", lambda: analysis_4(sb, n_boot, n_shuffle, args.quick))
    res["analysis_4"] = a4
    res["analysis_5"] = step("5 solvability", lambda: analysis_5(R, n_boot))
    res["wrong_reference"] = wrong_reference_check()
    res["analysis_6"] = step("6 ICC", lambda: analysis_6(R, n_boot))
    res["analysis_7"] = step("7 Table 2 vs 3", lambda: analysis_7(blocks, n_seeds_t2, n_seeds_t3))
    res["analysis_8"] = step("8 retest noise", lambda: analysis_8(R, n_boot))
    res["meta"]["runtime_min"] = (time.time() - t0) / 60
    R.to_csv(OUT / "labelled_rows.csv", index=False)
    (OUT / "results.json").write_text(json.dumps(to_json(res), indent=2))
    write_md(res, OUT / "RESULTS.md")
    print(f"wrote {OUT / 'results.json'} and {OUT / 'RESULTS.md'} in {res['meta']['runtime_min']:.1f} min")


if __name__ == "__main__":
    main()
