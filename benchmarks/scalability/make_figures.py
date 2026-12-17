#!/usr/bin/env python3
"""
Figure: decomposition runtime (spm_21sym + NNLS, seconds) against p*k*r^2.
Gray dots: every synthetic run (results/matched_noise/*.csv and
results/inbetween/*.csv). Stars: the real datasets
(results/real_dataset_timings.json). Dashed line: least-squares fit of
log(runtime) on log(p*k*r^2) through the synthetic runs (its slope is printed).

    python make_figures.py      # -> figures/runtime_scaling.{png,pdf}
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
FS_LABEL, FS_TICK, FS_LEGEND = 9.5, 8.5, 8
REAL = {  # dataset -> (legend label, colour)
    "mnist": ("MNIST", "#0f6dbb"), "hm": ("Human–monkey", "#e6421c"), "tcga": ("TCGA", "#62a92d"),
    "luca": ("LuCA", "#a84616"), "bert": ("BERT", "#157b1e"), "perturbseq": ("Perturb-seq", "#802189"),
}


def load_synthetic():
    m = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RESULTS, "matched_noise", "*.csv")))])
    ib = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RESULTS, "inbetween", "*.csv")))])
    syn = pd.concat([m[["p", "k", "r"]].assign(t=m.t_decompose), ib[["p", "k", "r"]].assign(t=ib.t_total)],
                    ignore_index=True)
    syn["x"] = syn.p * syn.k * syn.r ** 2
    return syn


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", default=os.path.join(RESULTS, "real_dataset_timings.json"))
    args = ap.parse_args()

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                         "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42})
    syn = load_synthetic()
    a, b = np.polyfit(np.log(syn.x), np.log(syn.t), 1)

    with open(args.real) as f:
        real = pd.DataFrame(json.load(f))
    real["t"] = real.t_svd + real.t_nnls
    real["x"] = real.p * real.k * real.r ** 2

    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    ax.scatter(syn.x, syn.t, s=13, alpha=0.4, color="#999999", linewidths=0, label="synthetic sweep", zorder=2)
    xs = np.geomspace(syn.x.min(), max(syn.x.max(), real.x.max()), 200)
    ax.plot(xs, np.exp(b) * xs ** a, color="black", lw=1.3, ls="--", zorder=3)     # no legend entry
    for _, row in real.iterrows():
        label, color = REAL[row["name"]]
        ax.scatter(row.x, row.t, s=95, marker="*", color=color, edgecolor="black", linewidth=0.7, zorder=5,
                   label=f"{label} (p={row.p}, k={row.k}, r={row.r})")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("p · k · r²", fontsize=FS_LABEL); ax.set_ylabel("runtime (s)", fontsize=FS_LABEL)
    ax.tick_params(labelsize=FS_TICK)
    ax.grid(True, which="both", alpha=0.2)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor="none", fontsize=FS_LEGEND, ncol=1,
              labelspacing=0.45, handletextpad=0.5, borderaxespad=0.4, markerscale=0.8)
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, "figures", f"runtime_scaling.{ext}"), dpi=300)
    plt.close(fig)
    print(f"figures/runtime_scaling.{{png,pdf}}: fit exponent {a:.3f}, {len(syn)} synthetic runs")


if __name__ == "__main__":
    main()
