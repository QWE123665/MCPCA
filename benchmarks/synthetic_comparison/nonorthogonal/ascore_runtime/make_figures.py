#!/usr/bin/env python3
"""
Figure: 1 - Ascore vs runtime, 13 methods, one dot per trial (non-orthogonal
A, p=100, k=50, r=60, N=1000 samples per context, 40 trials with a fresh
ground truth each). These are the p=100 runs of the p, k, r sweep:
../../pkr_sweep/results/pkr_sweep_runs.csv, sweep == "p", value == 100.

Each method's first trial (trial 0) is dropped because its runtime includes
one-off start-up cost (imports, JIT compilation, MATLAB warm-up), leaving 39
dots per method. Both axes log scale.

    python make_figures.py          # -> figures/ascore_runtime.{png,pdf}
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from plot_style import SCATTER_COLOR, LABELS, FIGSIZE, AXES_RECT, EPS, use_panel_fonts  # noqa: E402

RUNS = os.path.join(HERE, "..", "..", "pkr_sweep", "results", "pkr_sweep_runs.csv")
FIG_DIR = os.path.join(HERE, "figures")
P = 100
# Drawn back to front: the strongest methods last, on top.
DRAW_ORDER = ["PCA-C", "PCA-STACK", "QRJ1D", "HOGSVD", "FFDIAG-nonortho", "tensorlab_nls_svdinit", "PCA/SVD",
              "Jennrich", "tensorlab_nls_jennrichinit", "ALS", "tensorlab_minf", "tensorlab_nls", "MCPCA"]


def main():
    df = pd.read_csv(RUNS)
    df = df[(df.sweep == "p") & (df.value == P) & (df.trial != 0)]
    assert set(df.method) == set(DRAW_ORDER), sorted(df.method.unique())
    use_panel_fonts()
    fig = plt.figure(figsize=FIGSIZE)
    ax = fig.add_axes(AXES_RECT)
    for method in DRAW_ORDER:
        sub = df[df.method == method]
        ax.scatter(sub.time, np.clip(1 - sub.ascore, EPS, None), color=SCATTER_COLOR[method], label=LABELS[method],
                   marker="o", s=14, alpha=0.9, edgecolors="none")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Runtime (s)", fontsize=9); ax.set_ylabel("1 - Ascore", fontsize=9)
    ax.tick_params(labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(True); spine.set_linewidth(1.0); spine.set_color("black")
    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"ascore_runtime.{ext}"), dpi=300)
    print("saved", os.path.join(FIG_DIR, "ascore_runtime.{png,pdf}"))


if __name__ == "__main__":
    main()
