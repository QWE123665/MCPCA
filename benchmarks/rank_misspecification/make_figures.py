#!/usr/bin/env python3
"""
Rank-misspecification figure (p=100, k=50, r_true=30, 50 trials per r_fit),
drawn from results/rank_misspecification_results.csv.

Left: 1 - Ascore vs r_fit, log scale (lower = better). Right: runtime, log scale.
Points are 10%-trimmed means; error bars span the trimmed low/high values.
The legend is saved as its own image so it can be placed separately.

    python make_figures.py

Writes figures/rank_misspecification.{png,pdf} and figures/rank_misspecification_legend.{png,pdf}.
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "results", "rank_misspecification_results.csv")
FIG_DIR = os.path.join(HERE, "figures")
R_TRUE = 30
EPS = 1e-6                                   # floor for 1 - Ascore on the log axis

# method -> (color, marker, line width, marker size, alpha); same palette as the synthetic comparison
STYLE = {
    "MSPM":     ("#0f6dbb", "o", 2.4, 7.5, 1.0),
    "NLS":      ("#2e7d32", "s", 1.6, 5.5, 0.9),
    "ALS":      ("#e8651a", "^", 1.6, 5.5, 0.9),
    "Jennrich": ("#d1495b", "<", 1.6, 5.5, 0.9),
    "PCA/SVD":  ("#9e9e9e", "d", 1.6, 5.5, 0.9),
}
ORDER = ["PCA/SVD", "Jennrich", "ALS", "NLS", "MSPM"]    # draw order, MCPCA on top
LEGEND_ORDER = ["MSPM", "NLS", "ALS", "Jennrich", "PCA/SVD"]
DISPLAY_NAME = {"MSPM": "MCPCA"}    # method key in the results CSV -> legend label


def one_minus(ascore):
    return np.clip(1 - np.asarray(ascore), EPS, None)


def errorbar(ax, x, y, lo, hi, method):
    color, marker, lw, ms, alpha = STYLE[method]
    ax.errorbar(x, y, yerr=[np.maximum(y - lo, 0), np.maximum(hi - y, 0)], color=color, alpha=alpha,
                marker=marker, lw=lw, ms=ms, mec="white", mew=0.6, elinewidth=1.0, capsize=2.5, capthick=1.0,
                zorder=3 + ORDER.index(method))


def style_axes(ax):
    ax.axvline(R_TRUE, color="0.7", ls=":", lw=1.3, zorder=1)
    ax.set_xlabel(r"$r_{\mathrm{fit}}$")
    ax.set_xticks([20, 25, 30, 35, 40])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", lw=0.5, alpha=0.5)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 11, "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                         "mathtext.it": "Arial:italic", "axes.linewidth": 0.9, "pdf.fonttype": 42, "ps.fonttype": 42})
    df = pd.read_csv(DATA_PATH)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(9.3, 3.5), gridspec_kw=dict(wspace=0.32))
    for m in ORDER:
        s = df[df.method == m].sort_values("value")
        x = s.value.values
        # a higher Ascore gives a smaller 1 - Ascore, so the trimmed high end is the lower error bar
        errorbar(axL, x, one_minus(s.ascore_trimmean), one_minus(s.ascore_trimhi), one_minus(s.ascore_trimlo), m)
        errorbar(axR, x, s.time_trimmean.values, s.time_trimlo.values, s.time_trimhi.values, m)
    style_axes(axL); style_axes(axR)
    axL.set_yscale("log")
    axL.set_ylabel("1 - Ascore")
    axR.set_ylabel("Runtime (s)"); axR.set_yscale("log")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"rank_misspecification.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # vertical legend as its own image (transparent background)
    fig = plt.figure(figsize=(1.35, 1.45))
    handles = []
    for m in LEGEND_ORDER:
        color, marker, lw, ms, alpha = STYLE[m]
        handles.append(Line2D([0], [0], color=color, alpha=alpha, marker=marker, lw=lw, ms=ms,
                              mec="white", mew=0.6, label=DISPLAY_NAME.get(m, m)))
    fig.legend(handles=handles, loc="center", frameon=False, ncol=1, fontsize=11, handlelength=2.2,
               labelspacing=0.7, borderaxespad=0)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"rank_misspecification_legend.{ext}"), dpi=300,
                    transparent=True, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("wrote", FIG_DIR)


if __name__ == "__main__":
    main()
