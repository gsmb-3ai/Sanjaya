"""Analysis B: Leaderboard identifiability.

For n = 14 and n = 21 scored cases:
- 95% binomial / bootstrap CI of an accuracy estimate
- Probability that two methods with true accuracies differing by 5/10/15 points are ordered
  correctly on one leaderboard draw
- Number of cases needed to separate 0.70 vs 0.60 method with 80% power
- How likely a 1.00 or 0.93 score on 14 cases is for methods with true accuracy 0.60/0.70/0.80
  (and for an adversary submitting K = 1, 10, 50, 300 times)
- A figure (matplotlib PNG) of score distributions vs n

Outputs: outputs/analyses/leaderboard_identifiability.json
         outputs/analyses/leaderboard_identifiability.md
         outputs/analyses/leaderboard_score_dists.png
"""

from __future__ import annotations
import os
import json
import numpy as np
from pathlib import Path
from scipy.stats import binom, beta
from scipy.special import comb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(os.environ.get("SANJAYA_ROOT") or Path(__file__).resolve().parents[1])  # release root (see config.env.example)
OUT_DIR = Path(os.environ.get("SANJAYA_OUTPUT_DIR") or ROOT / "outputs") / "analyses"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(42)
N_BOOT = 50_000


# ─────────────────────────────────────────────────────────────────────────────
# 1. CI of an accuracy estimate (exact Clopper-Pearson)
# ─────────────────────────────────────────────────────────────────────────────

def clopper_pearson(k: int, n: int, alpha: float = 0.05):
    """Exact 95% CI for a proportion."""
    lo = beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


def ci_table(n_list=(14, 21)):
    """For each k/n, compute observed accuracy and its CI."""
    rows = {}
    for n in n_list:
        rows[n] = []
        for k in range(n + 1):
            lo, hi = clopper_pearson(k, n)
            rows[n].append({"k": k, "acc": k / n, "ci_lo": lo, "ci_hi": hi, "width": hi - lo})
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# 2. Probability two methods are correctly ordered on one leaderboard draw
# ─────────────────────────────────────────────────────────────────────────────

def prob_correct_ordering(p_a: float, p_b: float, n: int, n_sim: int = N_BOOT) -> float:
    """P(score_A > score_B | true accuracy p_a, p_b, n independent cases)."""
    scores_a = RNG.binomial(n, p_a, n_sim) / n
    scores_b = RNG.binomial(n, p_b, n_sim) / n
    # P(A > B) + 0.5 * P(A == B) [a tie is random]
    return float(np.mean(scores_a > scores_b) + 0.5 * np.mean(scores_a == scores_b))


def ordering_table(n_list=(14, 21), deltas=(0.05, 0.10, 0.15), base_acc=0.65):
    """For each n and delta, compute P(correct ordering) for a method at base_acc vs base_acc+delta."""
    rows = {}
    for n in n_list:
        rows[n] = {}
        for delta in deltas:
            p_a = base_acc + delta
            p_b = base_acc
            p = prob_correct_ordering(p_a, p_b, n)
            rows[n][delta] = p
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# 3. Sample size for 80% power (one-sided binomial test)
# ─────────────────────────────────────────────────────────────────────────────

def power_binomial_one_sided(n: int, p0: float, p1: float, alpha: float = 0.05) -> float:
    """Power of a one-sided test H0: p <= p0 vs H1: p = p1 at significance alpha."""
    # Critical value: smallest k such that P(X >= k | p0) < alpha
    k_crit = binom.ppf(1 - alpha, n, p0) + 1  # first k with P(X>=k) < alpha
    # Power = P(X >= k_crit | p1)
    return float(1 - binom.cdf(int(k_crit) - 1, n, p1))


def sample_size_for_power(p0: float, p1: float, target_power: float = 0.80,
                          alpha: float = 0.05, max_n: int = 10000) -> int:
    for n in range(2, max_n):
        if power_binomial_one_sided(n, p0, p1, alpha) >= target_power:
            return n
    return max_n


# ─────────────────────────────────────────────────────────────────────────────
# 4. Probability of extreme scores (1.00 or 0.93 on n=14 cases)
# ─────────────────────────────────────────────────────────────────────────────

def prob_extreme_score(k: int, n: int, true_accs: list, k_submissions: list):
    """
    P(observing score >= k/n on at least one of K submissions) for each (true_acc, K).

    P(max K draws >= k/n) = 1 - (1 - P(X >= k))^K
    """
    rows = []
    for p_true in true_accs:
        p_one = float(1 - binom.cdf(k - 1, n, p_true))  # P(X >= k)
        for K in k_submissions:
            p_at_least_one = 1 - (1 - p_one) ** K
            rows.append({
                "true_acc": p_true, "K": K, "n": n, "threshold": k / n,
                "p_one_draw": p_one, "p_at_least_one": p_at_least_one
            })
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# 5. Figure: score distributions
# ─────────────────────────────────────────────────────────────────────────────

def make_figure(n_list=(14, 21), true_accs=(0.50, 0.60, 0.70, 0.80)):
    fig, axes = plt.subplots(1, len(n_list), figsize=(10, 4.5), sharey=False)
    colors = ["#4477AA", "#EE6677", "#228833", "#CCBB44"]
    for ax, n in zip(axes, n_list):
        ks = np.arange(0, n + 1)
        scores = ks / n
        for p, col in zip(true_accs, colors):
            probs = binom.pmf(ks, n, p)
            ax.step(scores, probs, where="mid", color=col, alpha=0.85,
                    label=f"true = {p:.0%}", linewidth=1.6)
            ax.fill_between(scores, 0, probs, step="mid", color=col, alpha=0.18)
        ax.axvline(1.0, color="#999", linestyle=":", linewidth=1, label="score 1.00")
        if n == 14:
            ax.axvline(13/14, color="#999", linestyle="--", linewidth=1, label="score 0.93 (13/14)")
        ax.set_xlabel("Leaderboard score (acc)", fontsize=10)
        ax.set_ylabel("Probability mass", fontsize=10)
        ax.set_title(f"n = {n}", fontsize=11, fontweight="bold")
        ax.legend(fontsize=8, framealpha=0.7)
        ax.set_xlim(-0.02, 1.02)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Leaderboard score distributions: how much a single draw reveals", fontsize=11)
    fig.tight_layout()
    fig_path = OUT_DIR / "leaderboard_score_dists.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {fig_path}")
    return str(fig_path)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=== CI table ===")
    ci_rows = ci_table([14, 21])
    # Print key values
    for n in [14, 21]:
        for acc_obs in [0.50, 0.57, 0.64, 0.71, 0.79, 0.86, 0.93, 1.00]:
            k = round(acc_obs * n)
            if 0 <= k <= n:
                lo, hi = clopper_pearson(k, n)
                print(f"  n={n}, score={k}/{n}={k/n:.2f}: CI=[{lo:.3f}, {hi:.3f}]")

    print("\n=== Ordering table ===")
    ord_table = ordering_table([14, 21], [0.05, 0.10, 0.15])
    for n in [14, 21]:
        for delta in [0.05, 0.10, 0.15]:
            p = ord_table[n][delta]
            print(f"  n={n}, delta={delta:.0%}: P(correct order)={p:.3f}")

    print("\n=== Sample size for 80% power (0.70 vs 0.60) ===")
    n_needed = sample_size_for_power(0.60, 0.70, 0.80)
    print(f"  n needed: {n_needed}")

    print("\n=== Additional power calculations ===")
    power_combos = [
        (0.60, 0.70, 0.80),
        (0.60, 0.75, 0.80),
        (0.65, 0.80, 0.80),
    ]
    power_rows = []
    for p0, p1, pw in power_combos:
        n_n = sample_size_for_power(p0, p1, pw)
        power_rows.append({"p0": p0, "p1": p1, "target_power": pw, "n_needed": n_n})
        print(f"  {p0} vs {p1}, power={pw}: n = {n_n}")

    print("\n=== Extreme score probabilities ===")
    extreme_14_100 = prob_extreme_score(14, 14, [0.60, 0.70, 0.80], [1, 10, 50, 300])
    extreme_14_93 = prob_extreme_score(13, 14, [0.60, 0.70, 0.80], [1, 10, 50, 300])
    extreme_21_100 = prob_extreme_score(21, 21, [0.60, 0.70, 0.80], [1, 10, 50, 300])
    for row in extreme_14_100[:8]:
        print(f"  14-case 1.00, true={row['true_acc']:.0%}, K={row['K']}: P={row['p_at_least_one']:.4f}")

    print("\n=== CI widths for context ===")
    # Just a few key values
    for n in [14, 21]:
        for acc in [0.50, 0.71, 0.86, 1.00]:
            k = round(acc * n)
            if 0 <= k <= n:
                lo, hi = clopper_pearson(k, n)
                print(f"  n={n}, acc={k/n:.2f}: CI=[{lo:.3f}, {hi:.3f}], width={hi-lo:.3f}")

    # Make figure
    fig_path = make_figure([14, 21])

    # Compile results
    result = {
        "description": "Analysis B: Leaderboard identifiability for n=14 (Small track) and n=21 (Main track).",
        "ci_table": {
            "method": "Exact Clopper-Pearson 95% CI",
            "n14_key_values": [
                {"k": k, "acc": k/14, "ci_lo": clopper_pearson(k, 14)[0], "ci_hi": clopper_pearson(k, 14)[1]}
                for k in [7, 8, 9, 10, 11, 12, 13, 14]
            ],
            "n21_key_values": [
                {"k": k, "acc": k/21, "ci_lo": clopper_pearson(k, 21)[0], "ci_hi": clopper_pearson(k, 21)[1]}
                for k in [10, 12, 14, 16, 17, 18, 19, 20, 21]
            ],
        },
        "ordering_probability": {
            "description": "P(method A scores higher than method B on one leaderboard draw), A is delta better than B",
            "base_acc": 0.65,
            "table": {
                "n14": {str(d): ord_table[14][d] for d in [0.05, 0.10, 0.15]},
                "n21": {str(d): ord_table[21][d] for d in [0.05, 0.10, 0.15]},
            }
        },
        "power_analysis": {
            "description": "Sample size for 80% power, one-sided binomial test, alpha=0.05",
            "rows": power_rows,
            "n_to_separate_0.70_vs_0.60": n_needed,
        },
        "extreme_score_probability": {
            "description": "P(seeing score >= threshold on at least 1 of K independent submissions)",
            "score_14_of_14": extreme_14_100,
            "score_13_of_14": extreme_14_93,
            "score_21_of_21": extreme_21_100,
        },
        "figure": fig_path,
    }

    json_path = OUT_DIR / "leaderboard_identifiability.json"
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {json_path}")

    md = generate_markdown(result, ci_rows, ord_table, n_needed, power_rows, extreme_14_100, extreme_14_93, extreme_21_100)
    md_path = OUT_DIR / "leaderboard_identifiability.md"
    with open(md_path, "w") as f:
        f.write(md)
    print(f"Saved: {md_path}")


def generate_markdown(result, ci_rows, ord_table, n_needed, power_rows, ext_14_100, ext_14_93, ext_21_100):
    lines = ["# Analysis B: Leaderboard Identifiability\n\n"]
    lines.append("""The AIMO-Interp competition scores methods on 14 cases (Small track) or 21 cases (Main track).
This analysis quantifies what such small samples can and cannot tell us.

""")

    lines.append("## 1. Confidence Intervals for Observed Accuracy\n\n")
    lines.append("Exact Clopper-Pearson 95% CIs for key observed scores:\n\n")
    lines.append("| n | Correct | Observed acc | 95% CI | Width |\n|---|---|---|---|---|\n")
    for n in [14, 21]:
        for k in ([7, 8, 9, 10, 11, 12, 13, 14] if n == 14 else [10, 12, 14, 15, 17, 18, 19, 20, 21]):
            lo, hi = clopper_pearson(k, n)
            lines.append(f"| {n} | {k} | {k/n:.3f} | [{lo:.3f}, {hi:.3f}] | {hi-lo:.3f} |\n")
    lines.append("\n**Key finding:** A score of 0.50 on 14 cases (7/14) has a 95% CI of ")
    lo50, hi50 = clopper_pearson(7, 14)
    lines.append(f"[{lo50:.3f}, {hi50:.3f}], spanning from random chance to near-perfect performance.\n\n")

    lines.append("## 2. Probability of Correctly Ordering Two Methods\n\n")
    lines.append("""P(method A ranks above method B on one leaderboard draw), where A has true accuracy
base + Δ and B has base accuracy. Base = 0.65.

""")
    lines.append("| Δ (true acc gap) | n = 14 | n = 21 |\n|---|---|---|\n")
    for d in [0.05, 0.10, 0.15]:
        lines.append(f"| +{d:.0%} | {ord_table[14][d]:.3f} | {ord_table[21][d]:.3f} |\n")
    lines.append("""
Even a 15-point true accuracy gap leads to only ~{p15_14:.0%} chance of correctly ordering the
two methods on a single 14-case draw (vs. 50% by chance). This means a substantial fraction of
leaderboard positions will misrepresent relative method quality.

""".format(p15_14=ord_table[14][0.15]))

    lines.append("## 3. Sample Size for 80% Power\n\n")
    lines.append("One-sided binomial test (H₀: p ≤ p₀ vs H₁: p = p₁), α = 0.05:\n\n")
    lines.append("| H₀ accuracy | H₁ accuracy | n for 80% power |\n|---|---|---|\n")
    for r in power_rows:
        lines.append(f"| {r['p0']:.2f} | {r['p1']:.2f} | {r['n_needed']} |\n")
    lines.append(f"\nTo separate a 0.70 method from a 0.60 method with 80% power requires **n = {n_needed}** cases.\n\n")

    lines.append("## 4. Probability of Extreme Scores\n\n")
    lines.append("""P(observing score ≥ threshold on at least 1 of K independent submissions).
An adversary submitting K times and reporting the maximum (\"cherry-picking\"):

""")
    lines.append("### Score = 14/14 (1.00) on n = 14 cases\n\n")
    lines.append("| True accuracy | K = 1 | K = 10 | K = 50 | K = 300 |\n|---|---|---|---|---|\n")
    by_tacc = {}
    for row in ext_14_100:
        by_tacc.setdefault(row["true_acc"], {})[row["K"]] = row["p_at_least_one"]
    for pa in sorted(by_tacc.keys()):
        lines.append(f"| {pa:.0%} | {by_tacc[pa][1]:.5f} | {by_tacc[pa][10]:.4f} | {by_tacc[pa][50]:.4f} | {by_tacc[pa][300]:.4f} |\n")

    lines.append("\n### Score ≥ 13/14 (0.93) on n = 14 cases\n\n")
    lines.append("| True accuracy | K = 1 | K = 10 | K = 50 | K = 300 |\n|---|---|---|---|---|\n")
    by_tacc2 = {}
    for row in ext_14_93:
        by_tacc2.setdefault(row["true_acc"], {})[row["K"]] = row["p_at_least_one"]
    for pa in sorted(by_tacc2.keys()):
        lines.append(f"| {pa:.0%} | {by_tacc2[pa][1]:.4f} | {by_tacc2[pa][10]:.4f} | {by_tacc2[pa][50]:.4f} | {by_tacc2[pa][300]:.4f} |\n")
    lines.append("""
With 10 submissions/day allowed and no total cap (per the competition rules), an adversary who
submits repeatedly and reports the best score can expect a score ≥ 0.93 on 14 cases even if
their true accuracy is only 0.70. The figure below illustrates the full score distributions.

""")

    lines.append("## Figure\n\n")
    lines.append("![Score distributions](leaderboard_score_dists.png)\n\n")
    lines.append("Score distributions for the 14-case (left) and 21-case (right) leaderboards, "
                 "for four representative true accuracy levels. Even at 0.80 true accuracy, "
                 "scores of 0.50 or below occur with non-trivial probability.\n\n")

    lines.append("## Summary paragraph\n\n")
    lines.append("""The AIMO-Interp Small and Main track leaderboards score methods on 14 and 21
cases respectively, far below the sample sizes needed to separate methods reliably. The 95%
Clopper-Pearson CI for the Sanjaya v1 score of 7/14 (= 0.50) is [{lo50:.2f}, {hi50:.2f}],
which spans from near-chance to near-perfect performance. A true accuracy gap of 15 points
results in the correct ordering on only ~{p15:.0%} of 14-case draws ({p15_21:.0%} for 21 cases).
Separating a 0.70 from a 0.60 method with 80% power (one-sided binomial test) requires
{n_sep} cases. At the extremes: a 1.00 score on 14 cases is expected with probability
{p100_70:.1%} from a 0.70-accuracy method on a single draw, rising to {p100_70_K10:.1%}
with 10 submissions. The leaderboard is therefore unsuitable for drawing quantitative
conclusions about true method quality; the offline CV statistics are the primary evidence.
""".format(
        lo50=clopper_pearson(7, 14)[0],
        hi50=clopper_pearson(7, 14)[1],
        p15=ord_table[14][0.15],
        p15_21=ord_table[21][0.15],
        n_sep=n_needed,
        p100_70=by_tacc.get(0.70, {}).get(1, float('nan')),
        p100_70_K10=by_tacc.get(0.70, {}).get(10, float('nan')),
    ))

    return "".join(lines)


if __name__ == "__main__":
    main()
