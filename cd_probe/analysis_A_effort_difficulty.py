"""Analysis A: Effort vs difficulty.

Tests whether reasoning effort predicts fragility *within* problem, controlling for
problem-level difficulty.

(1) Among official problems labelled for ≥2 models: sign test on discordant pairs
    (model with higher z-effort → non-robust?)
(2) Partial correlation / logistic regression of non-robust on model-effort controlling
    for problem-level mean effort (z averaged across models), using grouped CV
(3) Problem-difficulty proxy (model-agnostic: mean accuracy across models, problem length)
    vs model-specific effort

Data sources:
- Official labels: data/train-main-v2.parquet
- Small model reasoning lengths: artifacts/gen/official36_scored.parquet (no Skywork),
  artifacts/gen/stage1sky_scored.parquet (Skywork, official problems)
- gpt-oss lengths: artifacts/bedrock_gptoss/calls.jsonl (variant=original) +
  artifacts/bedrock_gptoss/summary.parquet

Outputs: outputs/analyses/effort_vs_difficulty.json
         outputs/analyses/effort_vs_difficulty.md
"""

from __future__ import annotations
import os
import json, hashlib, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

ROOT = Path(os.environ.get("SANJAYA_ROOT") or Path(__file__).resolve().parents[1])  # release root (see config.env.example)
sys.path.insert(0, str(ROOT / "cd_probe"))

SEED = 42
RNG = np.random.default_rng(SEED)
N_BOOT = 2000


def pid(problem: str) -> str:
    return hashlib.sha1(problem.encode()).hexdigest()[:16]


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_official_labels():
    t = pd.read_parquet(ROOT / "data/train-main-v2.parquet")
    t = t[t.is_robust.notna()].copy()
    t["problem_id"] = t.problem.map(pid)
    return t


def load_small_model_lengths():
    """Load original-variant mean tokens for small models from official36 (excl Skywork) + stage1sky."""
    parts = []
    skywork = "Skywork/Skywork-OR1-Math-7B"
    for fname, excl in [("official36_scored.parquet", {skywork}), ("stage1sky_scored.parquet", set())]:
        fp = ROOT / "artifacts/gen" / fname
        if not fp.exists():
            continue
        df = pd.read_parquet(fp)
        if excl:
            df = df[~df.model_id.isin(excl)]
        df = df[df.variant == "original"].copy()
        parts.append(df[["model_id", "problem_id", "mean_tokens"]])
    if not parts:
        return pd.DataFrame(columns=["model_id", "problem_id", "mean_tokens"])
    return pd.concat(parts, ignore_index=True).groupby(
        ["model_id", "problem_id"], as_index=False).mean_tokens.mean()


def load_gptoss_lengths():
    """Load mean output tokens for gpt-oss variant=original from bedrock calls."""
    calls_path = ROOT / "artifacts/bedrock_gptoss/calls.jsonl"
    summ_path = ROOT / "artifacts/bedrock_gptoss/summary.parquet"
    if not calls_path.exists() or not summ_path.exists():
        return pd.DataFrame(columns=["problem_id", "effort", "mean_tokens"])
    summ = pd.read_parquet(summ_path)
    summ["problem_id"] = summ["problem"].map(pid)
    rows = []
    for line in open(calls_path):
        r = json.loads(line)
        if r.get("variant") == "original":
            rpid_map = dict(zip(summ[summ.effort == r["effort"]].row_index,
                                summ[summ.effort == r["effort"]].problem_id))
            rpid = rpid_map.get(r["row_index"])
            if rpid is not None:
                rows.append({"problem_id": rpid, "effort": r["effort"],
                             "output_tokens": r.get("output_tokens", np.nan)})
    if not rows:
        return pd.DataFrame(columns=["problem_id", "effort", "mean_tokens"])
    df = pd.DataFrame(rows).dropna(subset=["output_tokens"])
    agg = df.groupby(["problem_id", "effort"], as_index=False).output_tokens.mean()
    agg["model_id"] = "openai/gpt-oss-120b"
    return agg.rename(columns={"output_tokens": "mean_tokens"})


def z_score_within_model(df: pd.DataFrame, group_col="model_id", val_col="log_tokens") -> pd.Series:
    """Z-score val_col within each group."""
    out = df[val_col].copy()
    for g, grp in df.groupby(group_col):
        mu, sd = grp[val_col].mean(), grp[val_col].std()
        if sd > 0:
            out.loc[grp.index] = (grp[val_col] - mu) / sd
        else:
            out.loc[grp.index] = 0.0
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Analysis 1: Sign test on discordant pairs
# ─────────────────────────────────────────────────────────────────────────────

def sign_test_discordant_pairs(merged: pd.DataFrame):
    """
    For each problem labelled for ≥2 models, look at pairs (model_i, model_j) on the same problem
    where exactly one is non-robust (discordant). Test whether the non-robust model has higher z-effort.
    """
    problems_multi = merged.groupby("problem_id").filter(lambda g: len(g) >= 2)

    concordant = 0
    discordant_correct = 0  # non-robust has higher z-effort
    discordant_wrong = 0
    discordant_pairs = []

    for pid_val, grp in problems_multi.groupby("problem_id"):
        grp = grp.sort_values("model_id").reset_index(drop=True)
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                row_i = grp.iloc[i]
                row_j = grp.iloc[j]
                robust_i = bool(row_i["is_robust"])
                robust_j = bool(row_j["is_robust"])
                z_i = row_i["z_effort"]
                z_j = row_j["z_effort"]
                if robust_i == robust_j:
                    concordant += 1
                else:
                    # Discordant: one robust, one not
                    # Does the non-robust model have higher z-effort?
                    non_robust_higher = (not robust_i and z_i > z_j) or (not robust_j and z_j > z_i)
                    discordant_pairs.append({
                        "problem_id": pid_val,
                        "model_i": row_i["model_id"],
                        "model_j": row_j["model_id"],
                        "robust_i": robust_i, "robust_j": robust_j,
                        "z_i": float(z_i), "z_j": float(z_j),
                        "non_robust_higher": non_robust_higher,
                    })
                    if non_robust_higher:
                        discordant_correct += 1
                    else:
                        discordant_wrong += 1

    n_disc = discordant_correct + discordant_wrong
    # Sign test: under H0, P(correct) = 0.5
    # Exact binomial test
    from scipy.stats import binomtest
    result_bt = binomtest(discordant_correct, n_disc, 0.5, alternative="greater")
    pval = result_bt.pvalue

    return {
        "n_concordant_pairs": concordant,
        "n_discordant_pairs": n_disc,
        "discordant_correct_direction": discordant_correct,
        "discordant_wrong_direction": discordant_wrong,
        "sign_test_p": float(pval) if n_disc > 0 else float("nan"),
        "pairs": discordant_pairs,
        "note": f"n_discordant={n_disc}; sign test of whether non-robust model has higher z-effort",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Analysis 2: Partial correlation controlling for problem-level mean effort
# ─────────────────────────────────────────────────────────────────────────────

def partial_correlation_analysis(merged: pd.DataFrame):
    """
    For each row: is_robust ~ z_effort + problem_mean_z_effort
    Partial correlation of non-robust on z_effort after controlling for problem-level mean.

    Also logistic regression with grouped CV.
    """
    # problem_mean_z = mean z_effort across models for each problem
    prob_mean = merged.groupby("problem_id")["z_effort"].mean().rename("prob_mean_z")
    merged2 = merged.merge(prob_mean, on="problem_id", how="left")
    merged2["z_effort_resid"] = merged2["z_effort"] - merged2["prob_mean_z"]
    merged2["non_robust"] = (~merged2["is_robust"]).astype(int)

    # Partial Spearman: correlate residualized effort with non-robust
    rho_resid = float(spearmanr(merged2["z_effort_resid"], merged2["non_robust"])[0])
    pval_resid = float(spearmanr(merged2["z_effort_resid"], merged2["non_robust"])[1])

    # Raw Spearman
    rho_raw = float(spearmanr(merged2["z_effort"], merged2["non_robust"])[0])
    pval_raw = float(spearmanr(merged2["z_effort"], merged2["non_robust"])[1])

    # Logistic regression with grouped CV
    X = merged2[["z_effort", "prob_mean_z"]].to_numpy()
    y = merged2["non_robust"].to_numpy()
    groups = merged2["problem_id"].to_numpy()

    n_splits = min(6, len(set(groups)))
    oof_probs = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        if len(set(y[tr])) < 2:
            oof_probs[te] = y[tr].mean()
            continue
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        lr = LogisticRegression(C=1.0, solver="lbfgs").fit((X[tr] - mu) / sd, y[tr])
        oof_probs[te] = lr.predict_proba((X[te] - mu) / sd)[:, 1]

    auc_cv = float(roc_auc_score(y, oof_probs)) if len(set(y)) > 1 else float("nan")

    # Bootstrap CI for partial Spearman
    n = len(merged2)
    rho_boot = []
    for _ in range(N_BOOT):
        idx = RNG.integers(0, n, n)
        if len(set(merged2["non_robust"].to_numpy()[idx])) < 2:
            continue
        r = spearmanr(merged2["z_effort_resid"].to_numpy()[idx],
                      merged2["non_robust"].to_numpy()[idx])[0]
        rho_boot.append(r)
    ci_resid = np.percentile(rho_boot, [2.5, 97.5]).tolist() if rho_boot else [float("nan"), float("nan")]

    return {
        "n": len(merged2),
        "rho_z_effort_vs_non_robust": rho_raw,
        "p_raw": pval_raw,
        "rho_partial_resid_vs_non_robust": rho_resid,
        "p_partial": pval_resid,
        "ci95_partial": ci_resid,
        "auc_cv_logistic_z_effort_controlling_problem_mean": auc_cv,
        "note": "Residualized z_effort = z_effort minus problem-level mean z_effort across models",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Analysis 3: Problem-difficulty proxy vs effort
# ─────────────────────────────────────────────────────────────────────────────

def difficulty_proxy_analysis(merged: pd.DataFrame, labels: pd.DataFrame):
    """
    Problem-difficulty proxies (model-agnostic):
    - mean accuracy across models (from official labels)
    - mean reasoning length z-score across models (proxy for intrinsic difficulty)
    - problem text length (n_prompt_tokens if available, else len(problem))

    Compare against model-specific effort.
    """
    # Mean accuracy per problem
    prob_acc = labels.groupby("problem_id")["accuracy"].mean().rename("mean_acc")
    # Mean z-effort per problem (= problem-level difficulty in effort space)
    prob_effort = merged.groupby("problem_id")["z_effort"].mean().rename("mean_z_effort")
    # Problem text length
    if "problem" in labels.columns:
        prob_len = labels.groupby("problem_id")["problem"].first().str.len().rename("problem_char_len")
    else:
        prob_len = pd.Series(dtype=float, name="problem_char_len")

    # Model-specific z-effort correlation with mean accuracy
    merged_a = merged.merge(prob_acc, on="problem_id", how="left")
    rho_effort_acc = float(spearmanr(merged_a["z_effort"], merged_a["mean_acc"])[0]) if not merged_a.empty else float("nan")
    pval_effort_acc = float(spearmanr(merged_a["z_effort"], merged_a["mean_acc"])[1]) if not merged_a.empty else float("nan")

    # Effort vs problem mean z-effort (cross-model consistency)
    merged_b = merged.merge(prob_effort, on="problem_id", how="left")
    rho_within = float(spearmanr(merged_b["z_effort"], merged_b["mean_z_effort"])[0]) if not merged_b.empty else float("nan")
    pval_within = float(spearmanr(merged_b["z_effort"], merged_b["mean_z_effort"])[1]) if not merged_b.empty else float("nan")

    # Problem text length vs mean z-effort
    prob_len_df = labels.drop_duplicates("problem_id")[["problem_id", "problem"]].copy()
    prob_len_df["char_len"] = prob_len_df["problem"].str.len()
    merged_c = pd.merge(prob_effort.reset_index(), prob_len_df, on="problem_id", how="left")
    rho_len_effort = float(spearmanr(merged_c["char_len"], merged_c["mean_z_effort"])[0]) if len(merged_c) > 3 else float("nan")
    pval_len_effort = float(spearmanr(merged_c["char_len"], merged_c["mean_z_effort"])[1]) if len(merged_c) > 3 else float("nan")

    # What fraction of variance in a model's z_effort is problem-level vs model-specific?
    # ICC-like: ratio of between-problem variance to total variance
    if len(merged["problem_id"].unique()) > 1:
        prob_means = merged.groupby("problem_id")["z_effort"].mean()
        grand_mean = merged["z_effort"].mean()
        ss_between = sum(merged.groupby("problem_id").size() * (prob_means - grand_mean)**2)
        ss_total = sum((merged["z_effort"] - grand_mean)**2)
        icc = float(ss_between / ss_total) if ss_total > 0 else float("nan")
    else:
        icc = float("nan")

    return {
        "n_rows": len(merged),
        "n_problems": int(merged["problem_id"].nunique()),
        "rho_model_effort_vs_mean_accuracy": rho_effort_acc,
        "p_effort_vs_acc": pval_effort_acc,
        "rho_model_effort_vs_problem_mean_effort": rho_within,
        "p_effort_vs_prob_mean": pval_within,
        "rho_problem_char_len_vs_mean_z_effort": rho_len_effort,
        "p_len_vs_effort": pval_len_effort,
        "problem_level_variance_fraction_of_z_effort": icc,
        "note": ("ICC-like: fraction of total variance in z-effort that is between-problem "
                 "(vs within-problem, i.e. model-specific). High fraction => effort is mostly "
                 "problem-determined."),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    out_dir = Path(os.environ.get("SANJAYA_OUTPUT_DIR") or ROOT / "outputs") / "analyses"
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = load_official_labels()
    print(f"Official labels: {len(labels)} rows, {labels.problem_id.nunique()} unique problems")
    print(f"Models: {labels.model_id.unique()}")

    # Load reasoning lengths
    small_len = load_small_model_lengths()
    gptoss_len = load_gptoss_lengths()

    print(f"Small model length rows: {len(small_len)}")
    print(f"gpt-oss length rows: {len(gptoss_len)}")

    # Combine lengths
    # For gpt-oss: use the effort column as-is; for small models, effort = "default"
    small_len2 = small_len.copy()
    small_len2["effort"] = "default"
    gptoss_len2 = gptoss_len.copy()
    all_lengths = pd.concat([small_len2, gptoss_len2], ignore_index=True)

    # Z-score log tokens within each (model, effort) group
    all_lengths["log_tokens"] = np.log(all_lengths["mean_tokens"].clip(lower=1))
    all_lengths["z_effort"] = np.nan
    for (mid, eff), grp in all_lengths.groupby(["model_id", "effort"]):
        mu, sd = grp["log_tokens"].mean(), grp["log_tokens"].std()
        if sd > 0:
            all_lengths.loc[grp.index, "z_effort"] = (grp["log_tokens"] - mu) / sd
        else:
            all_lengths.loc[grp.index, "z_effort"] = 0.0

    # Merge with official labels
    # For gpt-oss, join on (model_id, problem_id, effort) = (reasoning_effort)
    # For small models, join on (model_id, problem_id)
    labels_with_effort = labels.copy()
    # is_robust is True/False
    labels_with_effort["is_robust"] = labels_with_effort["is_robust"].astype(bool)
    labels_with_effort["accuracy"] = labels_with_effort["is_robust"].astype(float)

    # Merge
    # For gpt-oss: join on model_id, problem_id, and effort==reasoning_effort
    # For small: join on model_id, problem_id (effort="default")
    merged_parts = []
    for mid in labels_with_effort["model_id"].unique():
        lab_m = labels_with_effort[labels_with_effort.model_id == mid].copy()
        if mid == "openai/gpt-oss-120b":
            len_m = all_lengths[all_lengths.model_id == mid].copy()
            # join on problem_id and effort
            m = lab_m.merge(len_m[["problem_id", "effort", "z_effort", "log_tokens", "mean_tokens"]],
                            left_on=["problem_id", "reasoning_effort"],
                            right_on=["problem_id", "effort"],
                            how="inner")
        else:
            len_m = all_lengths[(all_lengths.model_id == mid) & (all_lengths.effort == "default")].copy()
            m = lab_m.merge(len_m[["problem_id", "z_effort", "log_tokens", "mean_tokens"]],
                            on="problem_id", how="inner")
        merged_parts.append(m)

    if not merged_parts:
        print("ERROR: No merged data")
        return

    merged = pd.concat(merged_parts, ignore_index=True)
    print(f"\nMerged (labels + lengths): {len(merged)} rows, {merged.problem_id.nunique()} problems")
    print(f"Non-robust: {(~merged.is_robust).sum()} / {len(merged)}")

    # Analysis 1: Sign test
    print("\n=== Analysis 1: Sign test ===")
    sign_result = sign_test_discordant_pairs(merged)
    print(f"  Concordant pairs: {sign_result['n_concordant_pairs']}")
    print(f"  Discordant pairs: {sign_result['n_discordant_pairs']}")
    print(f"  Discordant correct direction: {sign_result['discordant_correct_direction']}")
    print(f"  Sign test p: {sign_result['sign_test_p']:.4f}")

    # Analysis 2: Partial correlation
    print("\n=== Analysis 2: Partial correlation ===")
    partial_result = partial_correlation_analysis(merged)
    print(f"  Raw Spearman: ρ={partial_result['rho_z_effort_vs_non_robust']:.3f}, p={partial_result['p_raw']:.4f}")
    print(f"  Partial Spearman (controlling problem mean): ρ={partial_result['rho_partial_resid_vs_non_robust']:.3f}, p={partial_result['p_partial']:.4f}, CI={partial_result['ci95_partial']}")
    print(f"  CV AUC (logistic with problem mean control): {partial_result['auc_cv_logistic_z_effort_controlling_problem_mean']:.3f}")

    # Analysis 3: Problem difficulty proxy
    print("\n=== Analysis 3: Difficulty proxy ===")
    diff_result = difficulty_proxy_analysis(merged, labels_with_effort)
    print(f"  Model effort vs mean accuracy: ρ={diff_result['rho_model_effort_vs_mean_accuracy']:.3f}, p={diff_result['p_effort_vs_acc']:.4f}")
    print(f"  Model effort vs problem mean effort: ρ={diff_result['rho_model_effort_vs_problem_mean_effort']:.3f}, p={diff_result['p_effort_vs_prob_mean']:.4f}")
    print(f"  Problem char len vs mean effort: ρ={diff_result['rho_problem_char_len_vs_mean_z_effort']:.3f}, p={diff_result['p_len_vs_effort']:.4f}")
    print(f"  Problem-level variance fraction: {diff_result['problem_level_variance_fraction_of_z_effort']:.3f}")

    # Compile
    result = {
        "description": "Analysis A: Effort vs difficulty. Tests whether reasoning effort predicts fragility within problem.",
        "data_summary": {
            "n_official_labels": int(len(labels)),
            "n_merged_rows": int(len(merged)),
            "n_problems": int(merged.problem_id.nunique()),
            "n_non_robust": int((~merged.is_robust).sum()),
            "models": merged.model_id.unique().tolist(),
        },
        "analysis_1_sign_test": sign_result,
        "analysis_2_partial_correlation": partial_result,
        "analysis_3_difficulty_proxy": diff_result,
    }

    def to_json_safe(obj):
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, bool):
            return bool(obj)
        if isinstance(obj, dict):
            return {k: to_json_safe(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [to_json_safe(v) for v in obj]
        return obj

    json_path = out_dir / "effort_vs_difficulty.json"
    with open(json_path, "w") as f:
        json.dump(to_json_safe(result), f, indent=2)
    print(f"\nSaved: {json_path}")

    md = generate_markdown(result, sign_result, partial_result, diff_result, merged)
    md_path = out_dir / "effort_vs_difficulty.md"
    with open(md_path, "w") as f:
        f.write(md)
    print(f"Saved: {md_path}")


def generate_markdown(result, sign_result, partial_result, diff_result, merged):
    n = result["data_summary"]["n_merged_rows"]
    n_probs = result["data_summary"]["n_problems"]
    n_nr = result["data_summary"]["n_non_robust"]

    lines = ["# Analysis A: Effort vs Difficulty\n\n"]
    lines.append(f"""**Data:** {n} official rows ({n_nr} non-robust, {n - n_nr} robust) across
{n_probs} problems and {len(result['data_summary']['models'])} models.
Reasoning lengths from vLLM 32k sampling (official problems, original variant);
gpt-oss from Bedrock (variant=original).
Z-effort = z-scored log(mean tokens) within each (model, effort) group.

*Caveat:* with only {n_probs} unique problems and {n} labelled rows, all within-problem
analyses are severely underpowered. The sign test and partial correlation results should
be interpreted as exploratory rather than confirmatory.

""")

    lines.append("## 1. Sign Test: Discordant Pairs Within Problem\n\n")
    lines.append(f"""Among official problems labelled for ≥2 models, we form all (model_i, model_j) pairs
sharing the same problem and look at discordant pairs (exactly one non-robust). The sign test
asks: does the non-robust model have higher z-effort?

""")
    lines.append(f"- Concordant pairs (same label): {sign_result['n_concordant_pairs']}\n")
    lines.append(f"- Discordant pairs (different labels): {sign_result['n_discordant_pairs']}\n")
    lines.append(f"- Non-robust model has higher z-effort: {sign_result['discordant_correct_direction']}\n")
    lines.append(f"- Non-robust model has lower z-effort: {sign_result['discordant_wrong_direction']}\n")
    if sign_result['n_discordant_pairs'] > 0:
        lines.append(f"- One-sided sign test p = {sign_result['sign_test_p']:.4f}\n\n")
    else:
        lines.append("- No discordant pairs found (all labelled problems have the same label across models)\n\n")

    if sign_result['n_discordant_pairs'] > 0 and sign_result['pairs']:
        lines.append("Discordant pairs:\n\n")
        lines.append("| Problem | Model i | Robust i | z-effort i | Model j | Robust j | z-effort j | NR higher? |\n|---|---|---|---|---|---|---|---|\n")
        for p in sign_result['pairs'][:10]:  # show up to 10
            lines.append(f"| {p['problem_id'][:8]}... | {p['model_i'].split('/')[-1]} | {p['robust_i']} | {p['z_i']:.2f} | {p['model_j'].split('/')[-1]} | {p['robust_j']} | {p['z_j']:.2f} | {p['non_robust_higher']} |\n")
        lines.append("\n")

    lines.append("## 2. Partial Correlation (Controlling for Problem-Level Mean Effort)\n\n")
    lines.append(f"""We test whether model-specific effort (above the problem average) predicts
non-robustness, after partialling out the problem-level mean z-effort.

- Raw Spearman(z-effort, non-robust): ρ = {partial_result['rho_z_effort_vs_non_robust']:.3f} (p = {partial_result['p_raw']:.4f}, n = {partial_result['n']})
- Partial Spearman(residualized z-effort, non-robust): ρ = {partial_result['rho_partial_resid_vs_non_robust']:.3f} (p = {partial_result['p_partial']:.4f})
  - 95% bootstrap CI: [{partial_result['ci95_partial'][0]:.3f}, {partial_result['ci95_partial'][1]:.3f}]
- Grouped-CV AUC, logistic regression on (z-effort, problem-mean z-effort): {partial_result['auc_cv_logistic_z_effort_controlling_problem_mean']:.3f}

""")

    lines.append("## 3. Problem-Difficulty Proxies\n\n")
    lines.append(f"""Model-agnostic difficulty proxies vs model-specific effort:

| Comparison | Spearman ρ | p-value |
|---|---|---|
| Model z-effort vs mean accuracy | {diff_result['rho_model_effort_vs_mean_accuracy']:.3f} | {diff_result['p_effort_vs_acc']:.4f} |
| Model z-effort vs problem mean z-effort | {diff_result['rho_model_effort_vs_problem_mean_effort']:.3f} | {diff_result['p_effort_vs_prob_mean']:.4f} |
| Problem char length vs problem mean z-effort | {diff_result['rho_problem_char_len_vs_mean_z_effort']:.3f} | {diff_result['p_len_vs_effort']:.4f} |

**Problem-level variance fraction of z-effort (ICC-like):** {diff_result['problem_level_variance_fraction_of_z_effort']:.3f}

This fraction measures how much of the variation in a model's z-effort is shared across
models (problem-determined) vs. model-specific. A high fraction means effort is mostly
a property of the problem, not the model; a low fraction means models differ substantially
in how hard they find each problem.

""")

    lines.append("## Summary paragraph\n\n")
    n_pairs = sign_result['n_concordant_pairs'] + sign_result['n_discordant_pairs']
    pct_concordant = 100 * sign_result['n_concordant_pairs'] / n_pairs if n_pairs > 0 else float('nan')
    lines.append(f"""The official labels are {pct_concordant:.0f}% problem-consistent across models
(across all multi-model problem pairs: {sign_result['n_concordant_pairs']}/{n_pairs} concordant;
15/16 unique multi-model problems have the same label for all models, per the project log),
leaving only {sign_result['n_discordant_pairs']} discordant model pairs across the full labelled set.
This severely limits within-problem analyses. Among the discordant pairs,
{sign_result['discordant_correct_direction']} of {sign_result['n_discordant_pairs']} show
the non-robust model had higher z-effort (sign test p = {sign_result['sign_test_p']:.2f}),
but the sample is too small to be conclusive. Pooled over all rows, model-specific effort
correlates with non-robustness (raw ρ = {partial_result['rho_z_effort_vs_non_robust']:.2f},
p = {partial_result['p_raw']:.3f}); after partialling out the problem-level mean effort, the
partial ρ = {partial_result['rho_partial_resid_vs_non_robust']:.2f}
(CI: [{partial_result['ci95_partial'][0]:.2f}, {partial_result['ci95_partial'][1]:.2f}]).
Problem-level effort accounts for approximately {diff_result['problem_level_variance_fraction_of_z_effort']:.0%}
of the total variance in z-effort, consistent with the observation that robustness labels are
mostly problem-level. **What cannot be concluded from this data:** because nearly all
within-problem variation is concordant (same label for all models), it is impossible to
disentangle model-level from problem-level contributions to fragility with the available n.
""")

    return "".join(lines)


if __name__ == "__main__":
    main()
