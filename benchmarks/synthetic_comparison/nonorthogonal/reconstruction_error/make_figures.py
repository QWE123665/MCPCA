#!/usr/bin/env python3
"""
Figures: reconstruction error vs number of samples per context (non-orthogonal
A, p=100, k=50, r=60), MCPCA and the three NLS variants, 20 fits each at the
18 sample sizes (results/fits/, from run_python_fits.py and run_matlab_fits.m).

Each fit gives T_hat_i = A diag(B_i) A^T. Its relative Frobenius error
||T_hat - X|| / ||X|| is measured against
  X = the population covariance tensor (rebuilt from ../generate_trials.py),
      figures/reconstruction_error_population.{png,pdf}; the dashed line is the
      sample covariance tensor's own error against the population;
  X = the sample covariance tensor the methods were fit to,
      figures/reconstruction_error_sample.{png,pdf}.
Point = median over the 20 fits, error bars = interquartile range. Also writes
every error to results/reconstruction_error.csv.

    python make_figures.py
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.io import loadmat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from generate_trials import N_LIST, population_tensor, trial_path  # noqa: E402
from plot_style import METHOD_STYLE, LABELS, FIGSIZE, AXES_RECT, use_panel_fonts  # noqa: E402

FITS_DIR = os.path.join(HERE, "results", "fits")
OUT_CSV = os.path.join(HERE, "results", "reconstruction_error.csv")
FIG_DIR = os.path.join(HERE, "figures")
LEGEND = ["MCPCA", "tensorlab_nls", "tensorlab_nls_svdinit", "tensorlab_nls_jennrichinit"]
DRAW = LEGEND[1:][::-1] + ["MCPCA"]          # MCPCA last, on top


def rel(X, Y):
    return np.linalg.norm(X - Y) / np.linalg.norm(Y)


def load_fits(path):
    if path.endswith(".mat"):
        d = loadmat(path)
        return np.moveaxis(d["As"], 2, 0), np.moveaxis(d["Bs"], 2, 0)
    d = np.load(path)
    return d["As"], d["Bs"]


def errors():
    Tp = population_tensor()
    IDX = range(len(N_LIST))
    T = {i: loadmat(trial_path(i))["T"] for i in IDX}
    rows = [dict(N=int(N_LIST[i]), method="sample covariance", rep=0, err_pop=rel(T[i], Tp), err_sample=np.nan)
            for i in IDX]
    for f in sorted(glob.glob(os.path.join(FITS_DIR, "fits_*_N*.*"))):
        method, i = re.match(r".*fits_(.+)_N(\d+)\.(?:mat|npz)$", f).groups()
        i = int(i)
        if method not in LEGEND:
            continue
        for rep, (A, B) in enumerate(zip(*load_fits(f))):
            Th = np.einsum("np,kp,mp->nmk", A, B, A)
            rows.append(dict(N=int(N_LIST[i]), method=method, rep=rep, err_pop=rel(Th, Tp), err_sample=rel(Th, T[i])))
    return pd.DataFrame(rows)


def panel(df, col, name):
    fig = plt.figure(figsize=FIGSIZE)
    ax = fig.add_axes(AXES_RECT)
    if col == "err_pop":
        sc = df[df.method == "sample covariance"].sort_values("N")
        ax.plot(sc.N, sc.err_pop, color="0.45", ls="--", lw=1.2, zorder=2)
    for m in DRAW:
        st, top = METHOD_STYLE[m], m == "MCPCA"
        g = df[df.method == m].groupby("N")[col]
        N, med, lo, hi = g.median().index.values, g.median().values, g.quantile(.25).values, g.quantile(.75).values
        ax.errorbar(N, med, yerr=[med - lo, hi - med], markersize=5.5 if top else 3.6, markerfacecolor=st["color"],
                    markeredgecolor="white", markeredgewidth=0.5, capsize=1.5, elinewidth=0.7,
                    linewidth=2.0 if top else 1.1, alpha=1 if top else 0.9, zorder=10 if top else 3, **st)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(4e-3, 2)
    ax.set_xlabel("Number of samples", fontsize=9); ax.set_ylabel("Reconstruction error", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6, zorder=0)
    h = [Line2D([0], [0], color=METHOD_STYLE[m]["color"], marker=METHOD_STYLE[m]["marker"],
                markersize=5.5 if m == "MCPCA" else 4.5, markeredgecolor="white", markeredgewidth=0.5,
                linewidth=2.0 if m == "MCPCA" else 1.3, label=LABELS[m]) for m in LEGEND]
    if col == "err_pop":
        h.append(Line2D([0], [0], color="0.45", ls="--", lw=1.2, label="Sample covariance"))
    ax.legend(handles=h, frameon=False, fontsize=5.8, loc="lower left", ncol=1, handlelength=1.6, labelspacing=0.3,
              borderaxespad=0.1)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"), dpi=300)
    plt.close(fig)


def main():
    df = errors()
    df.to_csv(OUT_CSV, index=False)
    print(df.groupby("method").N.nunique().to_string())
    use_panel_fonts(font_size=8)
    os.makedirs(FIG_DIR, exist_ok=True)
    panel(df, "err_pop", "reconstruction_error_population")
    panel(df, "err_sample", "reconstruction_error_sample")
    print("saved figures/reconstruction_error_{population,sample}.{png,pdf}")


if __name__ == "__main__":
    main()
