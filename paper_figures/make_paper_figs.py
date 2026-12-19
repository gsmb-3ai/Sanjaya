"""Paper figure: measured reasoning load of robust vs non-robust official rows, per model.

Reads paper/analyses/revision/labelled_rows.csv (written by cd_probe/analysis_F_revision.py; the
same rows and load definition as the revised Table 1) and writes fig_load_fragility.pdf here.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROWS = Path(__import__("os").environ.get("SANJAYA_OUTPUT_DIR", HERE.parents[0] / "outputs")) / "revision/labelled_rows.csv"
ROBUST, FRAGILE = "#2a78d6", "#eb6834"  # validated categorical slots 1-2 (light surface)
INK2, GRID = "#52514e", "#e4e3df"

plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "xtick.color": INK2, "font.family": "DejaVu Sans"})

d = pd.read_csv(ROWS)
names = {"Qwen/Qwen3.5-4B": "Qwen3.5-4B", "Skywork/Skywork-OR1-Math-7B": "Skywork-OR1-7B",
         "allenai/Olmo-3-7B-Think": "Olmo-3-7B-Think", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": "DeepSeek-R1-8B",
         "openai/gpt-oss-120b": "gpt-oss-120b (3 efforts)"}
order = list(names)
rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(5.5, 2.3))
for i, m in enumerate(order):
    g = d[d.model == m]
    base = len(order) - 1 - i
    for robust, color, marker, off in [(1, ROBUST, "o", 0.16), (0, FRAGILE, "^", -0.16)]:
        x = g.z[g.robust == robust].to_numpy()
        y = base + off + rng.uniform(-0.06, 0.06, len(x))
        ax.scatter(x, y, s=16, c=color, marker=marker, edgecolors="white", linewidths=0.6, zorder=3)
        if len(x):
            ax.plot([np.median(x)] * 2, [base + off - 0.12, base + off + 0.12], color=color, lw=2, zorder=4,
                    solid_capstyle="round")
ax.set_yticks(range(len(order)), [names[m] for m in reversed(order)])
ax.set_xlabel("measured reasoning load $z_m(x)$ (standardised log output length)")
ax.axvline(0, color=GRID, lw=1, zorder=1)
ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.scatter([], [], s=16, c=ROBUST, marker="o", label="robust")
ax.scatter([], [], s=16, c=FRAGILE, marker="^", label="non-robust")
ax.legend(loc="lower right", frameon=False, ncols=2, bbox_to_anchor=(1.0, 0.98), handletextpad=0.2, fontsize=7.5)
fig.tight_layout(pad=0.3)
fig.savefig(HERE / "fig_load_fragility.pdf")
print("wrote", HERE / "fig_load_fragility.pdf", len(d), "rows")
