#!/usr/bin/env python3
"""
Supplementary Figure S2B: 1 - Ascore against runtime for the 14 methods,
one dot per trial, log axes. Each method's first run (trial 0) is dropped,
since it includes one-off start-up costs (imports, JIT compilation), leaving
39 dots per method. MCPCA is drawn last, on top.

Reads results/results.csv (merge.py); writes figures/ascore_runtime.{png,pdf}.

    python make_figures.py
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
COLOR = {
    "MCPCA": (0.059, 0.427, 0.733),
    "tensorlab_nls": (0.180, 0.490, 0.196),
    "tensorlab_minf": (0.961, 0.671, 0.204),
    "tensorlab_als": (0.910, 0.396, 0.102),
    "FFDIAG": (0.659, 0.141, 0.227),
    "Jennrich": (0.820, 0.286, 0.357),
    "HOGSVD": (0.898, 0.541, 0.608),
    "tensorlab_nls_svdinit": (0.176, 0.353, 0.239),
    "tensorlab_nls_jennrichinit": (0.400, 0.733, 0.416),
    "PCA-STACK": (0.380, 0.380, 0.380),
    "PCA-C": (0.780, 0.780, 0.780),
    "PCA-SVD": (0.620, 0.620, 0.620),
    "SVD": (0.10, 0.07, 0.06),
    "Jacobi": (0.92, 0.10, 0.18),
}
DRAW_ORDER = ["PCA-C", "PCA-STACK", "SVD", "HOGSVD", "FFDIAG", "tensorlab_nls_svdinit", "PCA-SVD", "Jennrich",
              "tensorlab_nls_jennrichinit", "tensorlab_als", "tensorlab_minf", "tensorlab_nls", "Jacobi", "MCPCA"]

df = pd.read_csv(os.path.join(HERE, "results", "results.csv"))
assert set(df.method) == set(COLOR), sorted(df.method.unique())
df = df[df.trial != 0].copy()
df["y"] = np.clip(1 - df.ascore, 1e-6, None)

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42})
fig = plt.figure(figsize=(3.0, 3.0))
ax = fig.add_axes([0.25, 0.18, 0.72, 0.77])
for m in DRAW_ORDER:
    s = df[df.method == m]
    ax.scatter(s.time, s.y, color=COLOR[m], s=14, alpha=0.9, edgecolors="none")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Runtime (s)", fontsize=9)
ax.set_ylabel("1 - Ascore", fontsize=9)
ax.tick_params(labelsize=8)
for sp in ax.spines.values():
    sp.set_visible(True)
    sp.set_linewidth(1.0)
    sp.set_color("black")
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, "figures", f"ascore_runtime.{ext}"), dpi=300)
print(df.groupby("method")[["time", "y"]].median().round(4).to_string())
