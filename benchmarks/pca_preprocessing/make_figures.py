#!/usr/bin/env python3
"""
Figure: PCA preprocessing of the raw data before decomposing (p=1000, k=50,
r=20; see run_benchmark.py). Reads results/pca_preprocessing_results.csv.

y = 1 - Ascore on a log axis, where Ascore is sim_lifted_vs_true: the mean
over true components of the best |cosine| with the lifted decomposition. Same
quantity and axis as the rank-misspecification figure.

Points: mean Ascore over the 40 trials, plotted as 1 - mean.
Error bars: interquartile range (25th-75th percentile) of Ascore across
trials, transformed the same way. Dashed line: the direct decomposition's own
score (A_full vs A*). Dotted line: p_reduced = r.

    python make_figures.py      # -> figures/pca_preprocessing.{png,pdf}
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "results", "pca_preprocessing_results.csv")
R = 20
EPS = 1e-6      # keeps 1 - Ascore positive on the log axis if a score is exactly 1
BLUE = "#0f6dbb"  # MCPCA blue, as in the other benchmark figures


def one_minus(ascore):
    return np.clip(1 - np.asarray(ascore, dtype=float), EPS, None)


def main():
    df = pd.read_csv(DATA_PATH)
    g = df.groupby("p_reduced")["sim_lifted_vs_true"]
    x = g.mean().index.values
    mean = g.mean().values
    q25 = g.quantile(0.25).values
    q75 = g.quantile(0.75).values
    base = df.drop_duplicates("trial")["sim_full_vs_true"].mean()

    y = one_minus(mean)
    lo, hi = one_minus(q75), one_minus(q25)       # higher Ascore -> lower 1 - Ascore

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 11, "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                         "mathtext.it": "Arial:italic", "axes.linewidth": 0.9,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.axvline(R, color="0.7", ls=":", lw=1.3, zorder=1)
    ax.axhline(one_minus(base), color="0.55", ls="--", lw=1.4, zorder=2, label="direct decomposition")
    ax.errorbar(x, y, yerr=[np.maximum(y - lo, 0), np.maximum(hi - y, 0)], color=BLUE,
                marker="o", lw=2.4, ms=7.5, mec="white", mew=0.6, elinewidth=1.0,
                capsize=2.5, capthick=1.0, zorder=3, label=r"$A_{\mathrm{lifted}}$ vs. $A^{*}$")

    ax.set_xscale("log")
    ax.set_xticks([5, 10, 20, 50, 100, 200])
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlim(x.min() / 1.15, x.max() * 1.1)
    ax.set_xlabel("p_reduced")
    ax.set_yscale("log")
    ax.set_ylabel("1 - Ascore")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", lw=0.5, alpha=0.5)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, "figures", f"pca_preprocessing.{ext}"), dpi=300)
    plt.close(fig)
    print(f"{df.trial.nunique()} trials; direct 1-Ascore = {one_minus(base):.3g}; "
          f"plateau (p_reduced>=r) = {y[x >= R].mean():.3g}")


if __name__ == "__main__":
    main()
