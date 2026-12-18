#!/usr/bin/env python3
"""
Figure: Ascore and runtime vs p, k and r, 13 methods (non-orthogonal A,
baseline p=100, k=50, r=60). Reads results/pkr_sweep_summary.csv
(merge_results.py).

Columns: sweeps over p, k, r. Top row: 1 - Ascore; bottom row: runtime (s).
Median over 40 trials, error bars = interquartile range, both axes log
scale. MCPCA is drawn last and bolder. No legend (the sample-complexity
panel's legend serves).

    python make_figures.py          # -> figures/pkr_sweep.{png,pdf}
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from plot_style import METHOD_STYLE, METHOD_ORDER, EPS, use_panel_fonts  # noqa: E402

SUMMARY = os.path.join(HERE, "results", "pkr_sweep_summary.csv")
FIGURES = os.path.join(HERE, "figures")


def main():
    use_panel_fonts(8)
    df = pd.read_csv(SUMMARY)
    order = [m for m in METHOD_ORDER if m != "MCPCA"] + ["MCPCA"]
    fig, axes = plt.subplots(2, 3, figsize=(5.6, 4.1), gridspec_kw=dict(wspace=0.28, hspace=0.30))
    for j, sweep in enumerate("pkr"):
        sub = df[df.sweep == sweep]
        for i in range(2):
            ax = axes[i, j]
            for m in order:
                s = sub[sub.method == m].sort_values("value")
                if i == 0:
                    y = np.clip(1 - s["median"].values, EPS, None)
                    lo, hi = np.clip(1 - s["q75"].values, EPS, None), np.clip(1 - s["q25"].values, EPS, None)
                else:
                    y, lo, hi = s["time_median"].values, s["time_q25"].values, s["time_q75"].values
                top = m == "MCPCA"
                ax.errorbar(s["value"], y, yerr=[np.maximum(y - lo, 0), np.maximum(hi - y, 0)],
                            markersize=5.5 if top else 3.8, markerfacecolor=METHOD_STYLE[m]["color"],
                            markeredgecolor="white", markeredgewidth=0.6, capsize=2, elinewidth=0.8,
                            linewidth=2.0 if top else 1.1, alpha=1.0 if top else 0.9, zorder=10 if top else 3,
                            **METHOD_STYLE[m])
            ax.set_xscale("log")
            ax.set_yscale("log")
            xt = sorted(sub.value.unique())
            ax.set_xticks([60, 100, 200, 400] if sweep == "p" else [v for v in (10, 100) if min(xt) <= v <= max(xt)])
            ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
            ax.xaxis.set_minor_formatter(mticker.NullFormatter())
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e6e6e6", linewidth=0.6, zorder=0)
            ax.set_ylim((2e-5, 3) if i == 0 else (0.009, 1500))
            if j == 0:
                ax.set_ylabel("1 - Ascore" if i == 0 else "Runtime (s)", fontsize=9)
    os.makedirs(FIGURES, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGURES, f"pkr_sweep.{ext}"), dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
