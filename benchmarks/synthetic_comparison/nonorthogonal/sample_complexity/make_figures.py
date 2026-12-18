#!/usr/bin/env python3
"""
Figure: Ascore vs number of samples per context, 13 methods (non-orthogonal
A, p=100, k=50, r=60). Reads results/sample_complexity_summary.csv
(merge_results.py).

y = 1 - Ascore, median over 20 repeats, error bars = interquartile range;
both axes log scale, 18 sample sizes. MCPCA is drawn last and bolder.

    python make_figures.py          # -> figures/sample_complexity.{png,pdf}
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from plot_style import METHOD_STYLE, METHOD_ORDER, LABELS, FIGSIZE, AXES_RECT, EPS, use_panel_fonts  # noqa: E402

SUMMARY = os.path.join(HERE, "results", "sample_complexity_summary.csv")
FIG_DIR = os.path.join(HERE, "figures")


def main():
    S = pd.read_csv(SUMMARY)
    use_panel_fonts(font_size=8)
    fig = plt.figure(figsize=FIGSIZE)
    ax = fig.add_axes(AXES_RECT)
    for method in [m for m in METHOD_ORDER if m != "MCPCA"] + ["MCPCA"]:
        m = S[S.method == method].sort_values("N")
        if m.empty:
            continue
        y = np.clip(1 - m["median"].values, EPS, None)
        lo, hi = np.clip(1 - m["q75"].values, EPS, None), np.clip(1 - m["q25"].values, EPS, None)
        st, top = METHOD_STYLE[method], method == "MCPCA"
        ax.errorbar(m["N"], y, yerr=[np.maximum(y - lo, 0), np.maximum(hi - y, 0)], markersize=5.5 if top else 3.6,
                    markerfacecolor=st["color"], markeredgecolor="white", markeredgewidth=0.5, capsize=1.5,
                    elinewidth=0.7, linewidth=2.0 if top else 1.1, alpha=1 if top else 0.9, zorder=10 if top else 3,
                    **st)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-8, 3)
    ax.set_xlabel("Number of samples", fontsize=9); ax.set_ylabel("1 - Ascore", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6, zorder=0)
    handles = [Line2D([0], [0], color=METHOD_STYLE[m]["color"], marker=METHOD_STYLE[m]["marker"],
                      markersize=5.5 if m == "MCPCA" else 4.5, markeredgecolor="white", markeredgewidth=0.5,
                      linewidth=2.0 if m == "MCPCA" else 1.3, label=LABELS[m])
               for m in METHOD_ORDER if (S.method == m).any()]
    ax.legend(handles=handles, frameon=False, fontsize=5.8, loc="lower left", ncol=2, handlelength=1.6,
              columnspacing=0.8, labelspacing=0.3, borderaxespad=0.1)
    os.makedirs(FIG_DIR, exist_ok=True)
    name = "sample_complexity"
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"), dpi=300)
    print("saved", os.path.join(FIG_DIR, name + ".{png,pdf}"))


if __name__ == "__main__":
    main()
