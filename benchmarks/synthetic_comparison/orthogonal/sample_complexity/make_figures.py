#!/usr/bin/env python3
"""
Supplementary Figure S2C: 1 - Ascore against the number of samples per
context for the 14 methods, median and interquartile range over 20 repeats,
log axes, at the 18 sample sizes (about four per decade). MCPCA is drawn last, on top, and bolder.

Reads results/summary.csv (merge.py); writes figures/sample_complexity.{png,pdf}.

    python make_figures.py
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
# method: (legend label, colour, marker); legend order
STYLE = {
    "MCPCA":                      ("MCPCA", "#0f6dbb", "o"),
    "tensorlab_nls":              ("NLS", "#2e7d32", "s"),
    "tensorlab_nls_svdinit":      ("NLS SVD-init", "#2d5a3d", "D"),
    "tensorlab_nls_jennrichinit": ("NLS Jennrich-init", "#66bb6a", ">"),
    "tensorlab_minf":             ("MINF", "#f5ab34", "h"),
    "tensorlab_als":              ("ALS", "#e8651a", "^"),
    "Jennrich":                   ("Jennrich", "#d1495b", "<"),
    "PCA-SVD":                    ("PCA-SVD", "#9e9e9e", "d"),
    "FFDIAG":                     ("FFDIAG", "#a8243a", "v"),
    "Jacobi":                     ("Jacobi", "#eb1a2e", "H"),
    "SVD":                        ("SVD", "#1a1210", "8"),
    "HOGSVD":                     ("HOGSVD", "#e58a9b", "p"),
    "PCA-STACK":                  ("PCA-STACK", "#616161", "P"),
    "PCA-C":                      ("PCA-C", "#c7c7c7", "*"),
}

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 8, "axes.linewidth": 0.9, "pdf.fonttype": 42, "ps.fonttype": 42})
S = pd.read_csv(os.path.join(HERE, "results", "summary.csv"))
assert set(S.method) == set(STYLE), sorted(S.method.unique())

fig = plt.figure(figsize=(3.0, 3.0))
ax = fig.add_axes([0.25, 0.18, 0.72, 0.77])
for method in [m for m in STYLE if m != "MCPCA"] + ["MCPCA"]:
    m = S[S.method == method].sort_values("N")
    y = np.clip(1 - m["median"].values, 1e-6, None)
    lo, hi = np.clip(1 - m["q75"].values, 1e-6, None), np.clip(1 - m["q25"].values, 1e-6, None)
    _, color, marker = STYLE[method]
    top = method == "MCPCA"
    ax.errorbar(m["N"], y, yerr=[np.maximum(y - lo, 0), np.maximum(hi - y, 0)], color=color, marker=marker,
                markersize=5.5 if top else 3.6, markerfacecolor=color, markeredgecolor="white",
                markeredgewidth=0.5, capsize=1.5, elinewidth=0.7, linewidth=2.0 if top else 1.1,
                alpha=1 if top else 0.9, zorder=10 if top else 3)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_ylim(1e-8, 3)
ax.set_xlabel("Number of samples", fontsize=9)
ax.set_ylabel("1 - Ascore", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#e6e6e6", linewidth=0.6, zorder=0)
handles = [Line2D([0], [0], color=c, marker=mk, markersize=5.5 if m == "MCPCA" else 4.5, markeredgecolor="white",
                  markeredgewidth=0.5, linewidth=2.0 if m == "MCPCA" else 1.3, label=lab)
           for m, (lab, c, mk) in STYLE.items()]
ax.legend(handles=handles, frameon=False, fontsize=5.8, loc="lower left", ncol=2, handlelength=1.6,
          columnspacing=0.8, labelspacing=0.3, borderaxespad=0.1)
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, "figures", f"sample_complexity.{ext}"), dpi=300)
