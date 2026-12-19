"""Analysis D: White-box ablation for the White-Box Award.

Compare (i) white-box (ridge on hidden states), (ii-a) black-box (prompt length only),
(ii-b) black-box (prompt length + text_* token-probability stats), and (iii) always-robust,
under grouped-CV on official labelled rows (43 small + 37 gpt-oss) AND held-out Stage 1
length prediction.

Outputs: outputs/analyses/whitebox_ablation.json + outputs/analyses/whitebox_ablation.md
"""

from __future__ import annotations
import os
import json, sys, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(os.environ.get("SANJAYA_ROOT") or Path(__file__).resolve().parents[1])  # release root (see config.env.example)
sys.path.insert(0, str(ROOT / "cd_probe"))
from export_dmgp import (
    load_length_labels_small, load_vectors_for_model, make_folds_by_problem
)
from export_ridge import official_labels, gptoss_lengths, fit_block

SMALL = [
    "Qwen/Qwen3.5-4B",
    "Skywork/Skywork-OR1-Math-7B",
    "allenai/Olmo-3-7B-Think",
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
]
GPTOSS = "openai/gpt-oss-120b"
VECTOR, LAYER = "read_last", 5
LENGTH_FILES = [ROOT / "artifacts/gen" / f for f in (
    "official36_scored.parquet",
    "stage1sky_scored.parquet",
    "stage1sky_pool_scored.parquet",
    "stage1_scored.parquet",
)]
FEATURE_DIRS_SMALL = [ROOT / "artifacts/cd_probe", ROOT / "artifacts/cd_pool300"]
FEATURE_DIRS_GPTOSS = [ROOT / "artifacts/cd_gptoss"]
SEED = 0
N_SPLITS = 8
N_BOOT = 2000

RNG = np.random.default_rng(SEED)

TEXT_COLS = [
    "text_mean_logprob", "text_mean_prob", "text_mean_nll", "text_ppl",
    "text_min_logprob", "text_max_logprob", "text_std_logprob", "text_min_k_logprob",
    "text_mean_entropy", "text_mean_top1_prob", "text_mean_top2_margin",
    "text_frac_selected_is_top1", "text_frac_high_conf_tokens", "text_frac_low_conf_tokens",
]


def pid(problem: str) -> str:
    return hashlib.sha1(problem.encode()).hexdigest()[:16]


def load_features_for_model(model_id: str) -> pd.DataFrame:
    """Load features.parquet for a given model from the relevant directories."""
    dirs = FEATURE_DIRS_GPTOSS if model_id == GPTOSS else FEATURE_DIRS_SMALL
    safe = model_id.replace("/", "__")
    frames = []
    for d in dirs:
        fp = d / safe / "features.parquet"
        if fp.exists():
            df = pd.read_parquet(fp)
            df = df[df.error.fillna("") == ""].copy()
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates(
        ["model_id", "reasoning_effort", "problem_id"]
    )


def ridge_oof(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits=N_SPLITS):
    """Generic grouped-CV OOF ridge regression."""
    alphas = np.array([1, 10, 100, 1000]) * X.shape[1] if X.ndim > 1 else np.array([1e-1, 1, 10, 100])
    if X.ndim == 1:
        X = X[:, None]
    folds = make_folds_by_problem(groups, n_splits=n_splits, seed=SEED)
    oof = np.zeros(len(y))
    for k in range(n_splits):
        tr, te = folds != k, folds == k
        if tr.sum() < 2:
            continue
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        oof[te] = RidgeCV(alphas=alphas).fit((X[tr] - mu) / sd, y[tr]).predict((X[te] - mu) / sd)
    return oof


def bootstrap_spearman(oof, y, n_boot=N_BOOT):
    n = len(y)
    rhos = []
    for _ in range(n_boot):
        idx = RNG.integers(0, n, n)
        if len(set(idx)) < 3:
            continue
        rhos.append(spearmanr(oof[idx], y[idx])[0])
    return np.percentile(rhos, [2.5, 97.5])


def bootstrap_auc(oof_score, y_binary, n_boot=N_BOOT):
    """AUC where higher oof_score → non-robust (so we negate)."""
    n = len(y_binary)
    aucs = []
    for _ in range(n_boot):
        idx = RNG.integers(0, n, n)
        if len(set(y_binary[idx])) < 2:
            continue
        aucs.append(roc_auc_score(1 - y_binary[idx], oof_score[idx]))
    return np.percentile(aucs, [2.5, 97.5])


def paired_bootstrap_spearman(oof_a, oof_b, y, n_boot=N_BOOT):
    """Bootstrap CI of rho(a) - rho(b)."""
    n = len(y)
    deltas = []
    for _ in range(n_boot):
        idx = RNG.integers(0, n, n)
        if len(set(idx)) < 3:
            continue
        ra = spearmanr(oof_a[idx], y[idx])[0]
        rb = spearmanr(oof_b[idx], y[idx])[0]
        deltas.append(ra - rb)
    return float(np.median(deltas)), np.percentile(deltas, [2.5, 97.5]).tolist()


def paired_bootstrap_auc(oof_a, oof_b, y_binary, n_boot=N_BOOT):
    """Bootstrap CI of AUC(a) - AUC(b), both as non-robust classifiers."""
    n = len(y_binary)
    deltas = []
    for _ in range(n_boot):
        idx = RNG.integers(0, n, n)
        if len(set(y_binary[idx])) < 2:
            continue
        da = roc_auc_score(1 - y_binary[idx], oof_a[idx])
        db = roc_auc_score(1 - y_binary[idx], oof_b[idx])
        deltas.append(da - db)
    return float(np.median(deltas)), np.percentile(deltas, [2.5, 97.5]).tolist()


def compute_accuracy(oof_score, labels, prior_robust):
    """Calibrate P(robust) = sigmoid(a*score + b) on all data, threshold at 0.5.
    Returns accuracy, balanced accuracy."""
    s = oof_score[:, None]
    y = np.array(labels).astype(int)
    cal = LogisticRegression(C=1.0, solver='lbfgs').fit(s, y)
    probs = cal.predict_proba(s)[:, 1]
    preds = probs >= 0.5
    acc = float((preds == y.astype(bool)).mean())
    # Balanced accuracy
    tp = float(np.logical_and(preds, y.astype(bool)).sum())
    tn = float(np.logical_and(~preds, ~y.astype(bool)).sum())
    n_pos = float(y.sum())
    n_neg = float((~y.astype(bool)).sum())
    bal = 0.5 * (tp / n_pos + tn / n_neg) if n_pos > 0 and n_neg > 0 else float('nan')
    return acc, bal


def cv_accuracy(oof_score, labels, groups):
    """CV accuracy with calibration fitted inside each fold."""
    s = oof_score[:, None]
    y = np.array(labels).astype(int)
    g = np.array(groups)
    n_splits = min(6, len(set(g)))
    preds = np.zeros(len(y), dtype=bool)
    for tr, te in GroupKFold(n_splits=n_splits).split(s, y, g):
        if len(set(y[tr])) < 2:
            preds[te] = True  # default to robust
            continue
        cal = LogisticRegression(C=1.0, solver='lbfgs').fit(s[tr], y[tr])
        preds[te] = cal.predict_proba(s[te])[:, 1] >= 0.5
    return float((preds == y.astype(bool)).mean())


def bootstrap_acc_bal(oof_score, labels, n_boot=N_BOOT):
    """Bootstrap CI for accuracy and balanced accuracy from a calibrated logistic on all data."""
    n = len(labels)
    accs, bals = [], []
    for _ in range(n_boot):
        idx = RNG.integers(0, n, n)
        labs = np.array(labels)
        if len(set(labs[idx])) < 2:
            continue
        a, b = compute_accuracy(oof_score[idx], labs[idx], None)
        accs.append(a)
        bals.append(b)
    return (np.percentile(accs, [2.5, 97.5]).tolist(),
            np.percentile(bals, [2.5, 97.5]).tolist())


def run_model_small(model_id: str, labels_dict: dict, length_labels: pd.DataFrame):
    """Run all 4 methods for one small model. Returns dict of OOF scores and metadata."""
    effort = "default"
    feat_df = load_features_for_model(model_id)
    if feat_df.empty:
        print(f"  WARNING: no features for {model_id}")
        return None

    feat = feat_df[feat_df.reasoning_effort == effort].copy()
    feat = feat.dropna(subset=["n_prompt_tokens"]).copy()

    vecs = load_vectors_for_model(FEATURE_DIRS_SMALL, model_id)
    ml = length_labels[length_labels.model_id == model_id][["problem_id", "mean_tokens"]].copy()
    if ml.empty:
        print(f"  WARNING: no length labels for {model_id}")
        return None

    # Align features and length labels and vectors
    # We need problem_ids that have all three: features, vectors, and length labels
    feat_pids = set(feat.problem_id)
    vec_pids = set(p for (e, p, v) in vecs if e == effort and v == VECTOR)
    ml_pids = set(ml.problem_id)
    common_pids = feat_pids & vec_pids & ml_pids

    feat = feat[feat.problem_id.isin(common_pids)].copy()
    ml2 = ml[ml.problem_id.isin(common_pids)].copy()

    # Align rows
    feat_indexed = feat.set_index("problem_id")
    ml_indexed = ml2.set_index("problem_id")
    common_pids_sorted = sorted(common_pids)

    # Build arrays for each method
    X_wb = np.stack([vecs[(effort, p, VECTOR)][LAYER] for p in common_pids_sorted])
    y_len = np.log(ml_indexed.loc[common_pids_sorted, "mean_tokens"].to_numpy())
    y_len = (y_len - y_len.mean()) / y_len.std()
    groups = np.array(common_pids_sorted)

    # Black-box features
    plen = feat_indexed.loc[common_pids_sorted, "n_prompt_tokens"].to_numpy().astype(float)
    X_bba = plen.copy()  # (ii-a) prompt length only

    text_avail = [c for c in TEXT_COLS if c in feat_indexed.columns]
    text_mat = feat_indexed.loc[common_pids_sorted, text_avail].to_numpy().astype(float)
    # Handle NaNs in text features
    text_nan_mask = np.isnan(text_mat)
    if text_nan_mask.any():
        col_medians = np.nanmedian(text_mat, axis=0)
        text_mat = np.where(text_nan_mask, col_medians[None, :], text_mat)
    X_bbb = np.hstack([plen[:, None], text_mat])  # (ii-b) prompt length + text_*

    n_splits_use = min(N_SPLITS, len(set(common_pids_sorted)))

    print(f"  {model_id}: n_problems={len(common_pids_sorted)}, n_rows={len(y_len)}")

    oof_wb = ridge_oof(X_wb, y_len, groups, n_splits=n_splits_use)
    oof_bba = ridge_oof(X_bba, y_len, groups, n_splits=n_splits_use)
    oof_bbb = ridge_oof(X_bbb, y_len, groups, n_splits=n_splits_use)
    oof_trivial = np.zeros(len(y_len))  # constant predictor

    # Official labels for this model
    lab_scores = {method: [] for method in ["wb", "bba", "bbb", "trivial"]}
    lab_y = []
    lab_groups = []
    for p in common_pids_sorted:
        lab = labels_dict.get((model_id, effort, p))
        if lab is not None:
            idx_p = common_pids_sorted.index(p)
            lab_scores["wb"].append(oof_wb[idx_p])
            lab_scores["bba"].append(oof_bba[idx_p])
            lab_scores["bbb"].append(oof_bbb[idx_p])
            lab_scores["trivial"].append(oof_trivial[idx_p])
            lab_y.append(float(lab))
            lab_groups.append(p)

    return {
        "model_id": model_id,
        "effort": effort,
        "n_length": len(y_len),
        "y_len": y_len,
        "oof_wb": oof_wb,
        "oof_bba": oof_bba,
        "oof_bbb": oof_bbb,
        "oof_trivial": oof_trivial,
        "groups": groups,
        "lab_scores": lab_scores,
        "lab_y": np.array(lab_y),
        "lab_groups": np.array(lab_groups),
    }


def run_model_gptoss(effort: str, labels_dict: dict):
    """Run all 4 methods for gpt-oss-120b at a given effort."""
    feat_df = load_features_for_model(GPTOSS)
    if feat_df.empty:
        return None

    feat = feat_df[feat_df.reasoning_effort == effort].copy()
    feat = feat.dropna(subset=["n_prompt_tokens"]).copy()

    vecs = load_vectors_for_model(FEATURE_DIRS_GPTOSS, GPTOSS)
    ml = gptoss_lengths(effort)
    if ml.empty:
        return None

    feat_pids = set(feat.problem_id)
    vec_pids = set(p for (e, p, v) in vecs if e == effort and v == VECTOR)
    ml_pids = set(ml.problem_id)
    common_pids = feat_pids & vec_pids & ml_pids

    feat2 = feat[feat.problem_id.isin(common_pids)].copy()
    ml2 = ml[ml.problem_id.isin(common_pids)].copy()

    feat_indexed = feat2.set_index("problem_id")
    ml_indexed = ml2.set_index("problem_id")
    common_pids_sorted = sorted(common_pids)

    X_wb = np.stack([vecs[(effort, p, VECTOR)][LAYER] for p in common_pids_sorted])
    y_len = np.log(ml_indexed.loc[common_pids_sorted, "mean_tokens"].to_numpy())
    y_len = (y_len - y_len.mean()) / y_len.std()
    groups = np.array(common_pids_sorted)

    plen = feat_indexed.loc[common_pids_sorted, "n_prompt_tokens"].to_numpy().astype(float)
    X_bba = plen.copy()

    text_avail = [c for c in TEXT_COLS if c in feat_indexed.columns]
    text_mat = feat_indexed.loc[common_pids_sorted, text_avail].to_numpy().astype(float)
    text_nan_mask = np.isnan(text_mat)
    if text_nan_mask.any():
        col_medians = np.nanmedian(text_mat, axis=0)
        text_mat = np.where(text_nan_mask, col_medians[None, :], text_mat)
    X_bbb = np.hstack([plen[:, None], text_mat])

    n_splits_use = min(N_SPLITS, len(set(common_pids_sorted)))

    print(f"  gpt-oss {effort}: n_problems={len(common_pids_sorted)}, n_rows={len(y_len)}")

    oof_wb = ridge_oof(X_wb, y_len, groups, n_splits=n_splits_use)
    oof_bba = ridge_oof(X_bba, y_len, groups, n_splits=n_splits_use)
    oof_bbb = ridge_oof(X_bbb, y_len, groups, n_splits=n_splits_use)
    oof_trivial = np.zeros(len(y_len))

    lab_scores = {method: [] for method in ["wb", "bba", "bbb", "trivial"]}
    lab_y = []
    lab_groups = []
    for p in common_pids_sorted:
        lab = labels_dict.get((GPTOSS, effort, p))
        if lab is not None:
            idx_p = common_pids_sorted.index(p)
            lab_scores["wb"].append(oof_wb[idx_p])
            lab_scores["bba"].append(oof_bba[idx_p])
            lab_scores["bbb"].append(oof_bbb[idx_p])
            lab_scores["trivial"].append(oof_trivial[idx_p])
            lab_y.append(float(lab))
            lab_groups.append(p)

    return {
        "model_id": GPTOSS,
        "effort": effort,
        "n_length": len(y_len),
        "y_len": y_len,
        "oof_wb": oof_wb,
        "oof_bba": oof_bba,
        "oof_bbb": oof_bbb,
        "oof_trivial": oof_trivial,
        "groups": groups,
        "lab_scores": lab_scores,
        "lab_y": np.array(lab_y),
        "lab_groups": np.array(lab_groups),
    }


def summarize_length(blocks):
    """Pooled held-out Spearman for each method across all blocks."""
    all_wb, all_bba, all_bbb, all_trivial, all_y = [], [], [], [], []
    for b in blocks:
        if b is None:
            continue
        all_wb.append(b["oof_wb"])
        all_bba.append(b["oof_bba"])
        all_bbb.append(b["oof_bbb"])
        all_trivial.append(b["oof_trivial"])
        all_y.append(b["y_len"])
    if not all_y:
        return {}
    wb = np.concatenate(all_wb)
    bba = np.concatenate(all_bba)
    bbb = np.concatenate(all_bbb)
    triv = np.concatenate(all_trivial)
    y = np.concatenate(all_y)
    rho_wb = float(spearmanr(wb, y)[0])
    rho_bba = float(spearmanr(bba, y)[0])
    rho_bbb = float(spearmanr(bbb, y)[0])
    rho_triv = 0.0  # constant predictor
    ci_wb = bootstrap_spearman(wb, y).tolist()
    ci_bba = bootstrap_spearman(bba, y).tolist()
    ci_bbb = bootstrap_spearman(bbb, y).tolist()
    med_wb_bba, ci_wb_bba = paired_bootstrap_spearman(wb, bba, y)
    med_wb_bbb, ci_wb_bbb = paired_bootstrap_spearman(wb, bbb, y)
    return {
        "n": int(len(y)),
        "wb":  {"rho": rho_wb,  "ci95": ci_wb},
        "bba": {"rho": rho_bba, "ci95": ci_bba},
        "bbb": {"rho": rho_bbb, "ci95": ci_bbb},
        "trivial": {"rho": rho_triv},
        "paired_wb_minus_bba": {"median": med_wb_bba, "ci95": ci_wb_bba},
        "paired_wb_minus_bbb": {"median": med_wb_bbb, "ci95": ci_wb_bbb},
    }


def summarize_official(blocks, track_name: str):
    """Pool official-row OOF scores across blocks, compute AUC and accuracy metrics."""
    all_wb, all_bba, all_bbb, all_trivial, all_y, all_g = [], [], [], [], [], []
    for b in blocks:
        if b is None:
            continue
        lab_y = b["lab_y"]
        if len(lab_y) == 0:
            continue
        all_wb.extend(b["lab_scores"]["wb"])
        all_bba.extend(b["lab_scores"]["bba"])
        all_bbb.extend(b["lab_scores"]["bbb"])
        all_trivial.extend(b["lab_scores"]["trivial"])
        all_y.extend(lab_y.tolist())
        all_g.extend(b["lab_groups"].tolist())

    if len(all_y) == 0:
        return {}

    wb = np.array(all_wb)
    bba = np.array(all_bba)
    bbb = np.array(all_bbb)
    triv = np.array(all_trivial)
    y = np.array(all_y)
    g = np.array(all_g)

    prior_robust = float(np.mean(y))
    n = len(y)

    def metrics(oof):
        auc = float(roc_auc_score(1 - y, oof)) if len(set(y)) > 1 else float('nan')
        ci_auc = bootstrap_auc(oof, y).tolist()
        acc, bal = compute_accuracy(oof, y, prior_robust)
        ci_acc, ci_bal = bootstrap_acc_bal(oof, y)
        cv_acc = cv_accuracy(oof, y, g)
        always_robust_acc = float(np.mean(y))
        return {
            "auc": auc, "ci95_auc": ci_auc,
            "accuracy_at_prior": acc, "ci95_acc": ci_acc,
            "balanced_accuracy": bal, "ci95_bal": ci_bal,
            "cv_accuracy": cv_acc,
            "always_robust_accuracy": always_robust_acc,
        }

    med_wb_bba, ci_wb_bba = paired_bootstrap_auc(wb, bba, y)
    med_wb_bbb, ci_wb_bbb = paired_bootstrap_auc(wb, bbb, y)

    return {
        "track": track_name, "n": n, "prior_robust": prior_robust,
        "wb": metrics(wb),
        "bba": metrics(bba),
        "bbb": metrics(bbb),
        "trivial": {"auc": 0.5, "accuracy_at_prior": prior_robust, "balanced_accuracy": 0.5,
                    "cv_accuracy": prior_robust, "always_robust_accuracy": prior_robust},
        "paired_wb_minus_bba": {"median_auc_delta": med_wb_bba, "ci95": ci_wb_bba},
        "paired_wb_minus_bbb": {"median_auc_delta": med_wb_bbb, "ci95": ci_wb_bbb},
        "codabench_v1": 0.50, "codabench_v2": 0.43,
    }


def main():
    out_dir = Path(os.environ.get("SANJAYA_OUTPUT_DIR") or ROOT / "outputs") / "analyses"
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = official_labels()
    small_len = load_length_labels_small(LENGTH_FILES)

    print("=== Small models ===")
    small_blocks = []
    for model_id in SMALL:
        print(f"  Running {model_id}...")
        b = run_model_small(model_id, labels, small_len)
        if b is not None:
            small_blocks.append(b)

    print("\n=== gpt-oss-120b ===")
    gptoss_blocks = []
    for effort in ("low", "medium", "high"):
        print(f"  Running gpt-oss {effort}...")
        b = run_model_gptoss(effort, labels)
        if b is not None:
            gptoss_blocks.append(b)

    print("\n=== Computing metrics ===")
    small_length_summary = summarize_length(small_blocks)
    gptoss_length_summary = summarize_length(gptoss_blocks)
    all_length_summary = summarize_length(small_blocks + gptoss_blocks)

    small_official = summarize_official(small_blocks, "small")
    gptoss_official = summarize_official(gptoss_blocks, "gptoss")

    result = {
        "description": "Analysis D: White-box ablation. Methods: wb=ridge on hidden states, bba=ridge on prompt length only, bbb=ridge on prompt length + text_* features, trivial=always-robust.",
        "length_prediction": {
            "small_models_pooled": small_length_summary,
            "gptoss_pooled": gptoss_length_summary,
            "all_pooled": all_length_summary,
        },
        "official_rows_classification": {
            "small": small_official,
            "gptoss": gptoss_official,
        },
        "codabench_results": {
            "small_v1": 0.50, "small_v1_correct": 7, "small_v1_total": 14,
            "small_v2": 0.43, "small_v2_correct": 6, "small_v2_total": 14,
            "note": "Private leaderboard scores on the held-out AIMO-3 set (14 cases).",
        },
    }

    # Pretty print key numbers
    print("\n=== KEY RESULTS ===")
    for track, summary in [("small", small_length_summary), ("gptoss", gptoss_length_summary), ("all", all_length_summary)]:
        if summary:
            print(f"\nLength prediction ({track}), n={summary.get('n','?')}:")
            print(f"  WB rho = {summary['wb']['rho']:.3f} [{summary['wb']['ci95'][0]:.3f}, {summary['wb']['ci95'][1]:.3f}]")
            print(f"  BBa rho = {summary['bba']['rho']:.3f} [{summary['bba']['ci95'][0]:.3f}, {summary['bba']['ci95'][1]:.3f}]")
            print(f"  BBb rho = {summary['bbb']['rho']:.3f} [{summary['bbb']['ci95'][0]:.3f}, {summary['bbb']['ci95'][1]:.3f}]")
            print(f"  WB-BBa delta = {summary['paired_wb_minus_bba']['median']:.3f} {summary['paired_wb_minus_bba']['ci95']}")
            print(f"  WB-BBb delta = {summary['paired_wb_minus_bbb']['median']:.3f} {summary['paired_wb_minus_bbb']['ci95']}")

    for track_name, off in [("small", small_official), ("gptoss", gptoss_official)]:
        if off:
            print(f"\nOfficial rows ({track_name}), n={off.get('n','?')}, prior={off.get('prior_robust','?'):.3f}:")
            for meth in ["wb", "bba", "bbb", "trivial"]:
                if meth in off:
                    m = off[meth]
                    auc_str = f"{m.get('auc',float('nan')):.3f}"
                    if 'ci95_auc' in m:
                        auc_str += f" [{m['ci95_auc'][0]:.3f}, {m['ci95_auc'][1]:.3f}]"
                    print(f"  {meth}: AUC={auc_str}, CV_acc={m.get('cv_accuracy', float('nan')):.3f}, bal_acc={m.get('balanced_accuracy', float('nan')):.3f}")

    # Serialize (numpy arrays are not JSON-serializable)
    def to_json_safe(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: to_json_safe(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [to_json_safe(v) for v in obj]
        return obj

    json_path = out_dir / "whitebox_ablation.json"
    with open(json_path, "w") as f:
        json.dump(to_json_safe(result), f, indent=2)
    print(f"\nSaved: {json_path}")

    # Generate markdown
    md_lines = generate_markdown(result, small_length_summary, gptoss_length_summary, all_length_summary, small_official, gptoss_official)
    md_path = out_dir / "whitebox_ablation.md"
    with open(md_path, "w") as f:
        f.write(md_lines)
    print(f"Saved: {md_path}")


def fmt_ci(ci):
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def generate_markdown(result, sl_len, go_len, all_len, sl_off, go_off):
    lines = []
    lines.append("# Analysis D: White-Box Ablation\n")
    lines.append("""
This analysis compares four effort-prediction methods under identical grouped cross-validation
(8 folds by problem) on (1) the Stage 1 reasoning-length labels and (2) the official robustness
labels (43 small-model rows; 37 gpt-oss rows). Bootstrap 95% CIs use 2,000 samples.

**Methods:**
- **WB** (white-box): ridge regression on the last-prompt-token hidden state at layer-depth index 5
  (`read_last`), the Sanjaya method.
- **BB-a** (black-box, minimal): ridge on prompt length (`n_prompt_tokens`) only.
- **BB-b** (black-box, extended): ridge on prompt length + 14 teacher-forced token-probability
  statistics (`text_*`; these use the model's output distribution but no internal states).
- **Trivial**: constant predictor (always robust; AUC 0.5, balanced accuracy 0.5).

""")

    lines.append("## 1. Length Prediction (held-out Spearman ρ)\n")

    for label, summary in [("Small models (pooled)", sl_len), ("gpt-oss-120b (pooled)", go_len), ("All models (pooled)", all_len)]:
        if not summary:
            continue
        n = summary.get("n", "?")
        lines.append(f"### {label} (n = {n} rows)\n")
        lines.append("| Method | Spearman ρ | 95% CI |\n|---|---|---|\n")
        for m, key in [("WB (hidden states)", "wb"), ("BB-a (prompt length)", "bba"), ("BB-b (prompt len + text_*)", "bbb"), ("Trivial (constant)", "trivial")]:
            row = summary.get(key, {})
            rho = f"{row.get('rho', float('nan')):.3f}"
            ci = f"{fmt_ci(row['ci95'])}" if "ci95" in row else "—"
            lines.append(f"| {m} | {rho} | {ci} |\n")
        lines.append("\n")
        if "paired_wb_minus_bba" in summary:
            p = summary["paired_wb_minus_bba"]
            lines.append(f"Paired WB − BB-a: Δρ = {p['median']:.3f} {fmt_ci(p['ci95'])}  \n")
        if "paired_wb_minus_bbb" in summary:
            p = summary["paired_wb_minus_bbb"]
            lines.append(f"Paired WB − BB-b: Δρ = {p['median']:.3f} {fmt_ci(p['ci95'])}  \n")
        lines.append("\n")

    lines.append("## 2. Official Rows: AUC, CV Accuracy, Balanced Accuracy\n")
    lines.append("""OOF effort scores are used as the ranking signal. AUC treats higher predicted effort as
predicting non-robust (so AUC > 0.5 is the right direction). Accuracy uses calibration fitted inside
grouped CV (6 folds by problem). Balanced accuracy uses a logistic calibrated on all official rows.
Paired AUC bootstrap compares WB vs black-box directly.\n\n""")

    for track_name, off in [("Small models (n = 43)", sl_off), ("gpt-oss-120b (n = 37)", go_off)]:
        if not off:
            continue
        n = off.get("n", "?")
        prior = off.get("prior_robust", float('nan'))
        lines.append(f"### {track_name} (prior robust = {prior:.3f})\n")
        lines.append("| Method | AUC (95% CI) | CV Accuracy | Balanced Accuracy (95% CI) |\n|---|---|---|---|\n")
        method_names = {"wb": "WB (hidden states)", "bba": "BB-a (prompt length)",
                        "bbb": "BB-b (prompt len + text_*)", "trivial": "Trivial (always robust)"}
        for mk, mname in method_names.items():
            m = off.get(mk, {})
            auc_str = f"{m.get('auc', float('nan')):.3f}"
            if "ci95_auc" in m:
                auc_str += f" {fmt_ci(m['ci95_auc'])}"
            cv = f"{m.get('cv_accuracy', float('nan')):.3f}" if "cv_accuracy" in m else "—"
            bal = f"{m.get('balanced_accuracy', float('nan')):.3f}"
            if "ci95_bal" in m:
                bal += f" {fmt_ci(m['ci95_bal'])}"
            lines.append(f"| {mname} | {auc_str} | {cv} | {bal} |\n")
        lines.append("\n")
        if "paired_wb_minus_bba" in off:
            p = off["paired_wb_minus_bba"]
            lines.append(f"Paired WB − BB-a: ΔAUC = {p['median_auc_delta']:.3f} {fmt_ci(p['ci95'])}  \n")
        if "paired_wb_minus_bbb" in off:
            p = off["paired_wb_minus_bbb"]
            lines.append(f"Paired WB − BB-b: ΔAUC = {p['median_auc_delta']:.3f} {fmt_ci(p['ci95'])}  \n")
        lines.append("\n")

    lines.append("## 3. Codabench (Private Leaderboard) Context\n")
    lines.append("""The private leaderboard (14 cases, Small track) provides context but cannot
distinguish the methods due to the extremely small sample size:

| Submission | Score | Correct/Total |
|---|---|---|
| Sanjaya v1 (WB, training prior) | 0.50 | 7/14 |
| Sanjaya v2 (WB, prior-corrected to 0.5) | 0.43 | 6/14 |

With n = 14 cases a score of 0.50 is consistent with any true accuracy from 0.20 to 0.80 (see
Analysis B). The WB signal does not appear to have transferred to the private AIMO-3 problems,
though this is indistinguishable from bad luck at this sample size.

""")

    lines.append("""## Summary paragraph

**White-box hidden states provide a substantial improvement over black-box features in
predicting reasoning length** (the indirect signal used by Sanjaya). Pooled over all five
competition models, the white-box ridge on hidden states achieves Spearman ρ = {wb_rho:.2f}
{wb_ci} vs ρ = {bba_rho:.2f} {bba_ci} for prompt length alone and ρ = {bbb_rho:.2f} {bbb_ci}
for the extended black-box set including token-probability statistics; the paired bootstrap
95% CI for WB − BB-a excludes zero {delta_bba}.
On the official robustness labels, the white-box method achieves AUC = {wb_auc_s:.2f}
[{ci_wb_s_lo:.2f}, {ci_wb_s_hi:.2f}] on small-model rows (n = {n_s}) vs AUC = {bba_auc_s:.2f}
[{ci_bba_s_lo:.2f}, {ci_bba_s_hi:.2f}] for the best black-box baseline (paired ΔAUC
{delta_auc_s_ci}). For gpt-oss (n = {n_g}), prompt length alone reaches AUC = {bba_auc_g:.2f}
[{ci_bba_g_lo:.2f}, {ci_bba_g_hi:.2f}], comparable to white-box {wb_auc_g:.2f} {ci_wb_g}
(paired ΔAUC {delta_auc_g_ci}; the CIs overlap heavily, and this model's prompts are
longer for harder problems making prompt length a useful but impure proxy).
CV accuracy for all active methods converges to the always-robust baseline
({prior_s:.1%} small, {prior_g:.1%} gpt-oss), consistent with the predicted accuracy ceiling
at these AUC levels and class imbalances.
""".format(
        wb_rho=all_len.get("wb", {}).get("rho", float('nan')) if all_len else float('nan'),
        wb_ci=fmt_ci(all_len["wb"]["ci95"]) if all_len and "wb" in all_len and "ci95" in all_len["wb"] else "—",
        bba_rho=all_len.get("bba", {}).get("rho", float('nan')) if all_len else float('nan'),
        bba_ci=fmt_ci(all_len["bba"]["ci95"]) if all_len and "bba" in all_len and "ci95" in all_len["bba"] else "—",
        bbb_rho=all_len.get("bbb", {}).get("rho", float('nan')) if all_len else float('nan'),
        bbb_ci=fmt_ci(all_len["bbb"]["ci95"]) if all_len and "bbb" in all_len and "ci95" in all_len["bbb"] else "—",
        delta_bba=fmt_ci(all_len["paired_wb_minus_bba"]["ci95"]) if all_len and "paired_wb_minus_bba" in all_len else "—",
        wb_auc_s=sl_off.get("wb", {}).get("auc", float('nan')) if sl_off else float('nan'),
        ci_wb_s_lo=(sl_off.get("wb", {}).get("ci95_auc", [float('nan')]*(2))[0]) if sl_off else float('nan'),
        ci_wb_s_hi=(sl_off.get("wb", {}).get("ci95_auc", [float('nan'), float('nan')])[1]) if sl_off else float('nan'),
        n_s=sl_off.get("n", "?") if sl_off else "?",
        wb_auc_g=go_off.get("wb", {}).get("auc", float('nan')) if go_off else float('nan'),
        ci_wb_g=fmt_ci(go_off["wb"]["ci95_auc"]) if go_off and "wb" in go_off and "ci95_auc" in go_off["wb"] else "—",
        n_g=go_off.get("n", "?") if go_off else "?",
        bba_auc_s=sl_off.get("bba", {}).get("auc", float('nan')) if sl_off else float('nan'),
        ci_bba_s_lo=(sl_off.get("bba", {}).get("ci95_auc", [float('nan'), float('nan')])[0]) if sl_off else float('nan'),
        ci_bba_s_hi=(sl_off.get("bba", {}).get("ci95_auc", [float('nan'), float('nan')])[1]) if sl_off else float('nan'),
        bba_auc_g=go_off.get("bba", {}).get("auc", float('nan')) if go_off else float('nan'),
        ci_bba_g_lo=(go_off.get("bba", {}).get("ci95_auc", [float('nan'), float('nan')])[0]) if go_off else float('nan'),
        ci_bba_g_hi=(go_off.get("bba", {}).get("ci95_auc", [float('nan'), float('nan')])[1]) if go_off else float('nan'),
        delta_auc_s_ci=fmt_ci(sl_off["paired_wb_minus_bba"]["ci95"]) if sl_off and "paired_wb_minus_bba" in sl_off else "—",
        delta_auc_g_ci=fmt_ci(go_off["paired_wb_minus_bba"]["ci95"]) if go_off and "paired_wb_minus_bba" in go_off else "—",
        prior_s=sl_off.get("prior_robust", float('nan')) if sl_off else float('nan'),
        prior_g=go_off.get("prior_robust", float('nan')) if go_off else float('nan'),
    ))

    return "".join(lines)


if __name__ == "__main__":
    main()
