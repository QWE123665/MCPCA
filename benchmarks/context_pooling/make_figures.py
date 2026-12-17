#!/usr/bin/env python3
"""
Summary and figures for the context-pooling benchmark (see run_benchmark.py).
Reads results/context_pooling_results.csv (400 trials).

Per (tie, mean_spread, grouping, r_fit), the line is the 10%-trimmed mean of
Ascore over trials (drops the highest and lowest floor(0.1 n) trials); the
error bar is a 95% percentile-bootstrap CI of that trimmed mean (2000
resamples of trials). The unpooled k=12 result does not depend on
mean_spread or on what the mean is tied to, so it is drawn as the same
reference line in every panel.

    python make_figures.py
        -> results/context_pooling_summary.csv
           figures/context_pooling.{pdf,png}         r_fit = 10, 15, 20, 25 (one row each)
           figures/context_pooling_rfit10.{pdf,png}  r_fit = 10 only
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results", "context_pooling_results.csv")
FIGURES = os.path.join(HERE, "figures")
TRIM = 0.10
N_BOOT = 2000
TIES = ["g4", "g3", "context"]
TIE_TITLES = {"g4": "Mean shared within groups of 4",
              "g3": "Mean shared within groups of 3",
              "context": "Mean independent per context"}
GROUPINGS = [("k=12", "k=12 (unpooled)", "#6b6b6b"),
             ("k=3", "k=3 (pool groups of 4)", "#2f9e8f"),
             ("k=4", "k=4 (pool groups of 3)", "#8a4fd1")]


def trimmed_mean(x):
    x = np.sort(np.asarray(x))
    g = int(TRIM * len(x))
    return x[g:len(x) - g].mean()


def boot_ci(x, level=0.95, seed=0):
    """Percentile bootstrap CI of the trimmed mean (resampling trials)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    xs = np.sort(x[rng.integers(0, len(x), size=(N_BOOT, len(x)))], axis=1)
    g = int(TRIM * len(x))
    means = xs[:, g:len(x) - g].mean(axis=1)
    a = (1 - level) / 2
    return tuple(np.percentile(means, [100 * a, 100 * (1 - a)]))


def summarize(df):
    # broadcast the mean-independent unpooled reference to every tie/spread
    ref = df[df.grouping == "k=12"]
    pooled = df[df.grouping != "k=12"].assign(
        mean_spread=lambda d: d.mean_spread.astype(float))
    spreads = sorted(pooled.mean_spread.unique())
    full = pd.concat([pooled] + [ref.assign(tie=t, mean_spread=s)
                                 for t in TIES for s in spreads])
    rows = []
    for (tie, s, g, r), d in full.groupby(["tie", "mean_spread", "grouping", "r_fit"]):
        lo, hi = boot_ci(d.ascore.values)
        rows.append(dict(tie=tie, mean_spread=s, grouping=g, r_fit=r,
                         ascore_trim_mean=trimmed_mean(d.ascore),
                         ascore_boot_lo=lo, ascore_boot_hi=hi,
                         n_trials=d.trial.nunique()))
    return pd.DataFrame(rows)


def plot(S, out_stem, title=True):
    r_fits = sorted(S.r_fit.unique())
    xs = sorted(S.mean_spread.unique())
    pos = np.arange(len(xs))  # categorical x: spreads are roughly log-spaced
    fig, axes = plt.subplots(len(r_fits), 3, figsize=(10.5, 2.9 * len(r_fits)),
                             sharex=True, sharey=True, squeeze=False)
    for i, r in enumerate(r_fits):
        for j, tie in enumerate(TIES):
            ax = axes[i, j]
            for g, label, color in GROUPINGS:
                d = S[(S.tie == tie) & (S.grouping == g) & (S.r_fit == r)
                      ].sort_values("mean_spread")
                y = d.ascore_trim_mean.values
                ax.errorbar(pos, y,
                            yerr=[np.maximum(y - d.ascore_boot_lo.values, 0),
                                  np.maximum(d.ascore_boot_hi.values - y, 0)],
                            color=color, marker="o", ms=3, lw=1.5,
                            elinewidth=0.8, alpha=0.9, label=label)
            if i == 0:
                ax.set_title(TIE_TITLES[tie], fontsize=10)
            if j == 0:
                ax.set_ylabel(f"$r_{{fit}}$ = {r}\nAscore", fontsize=9)
            if i == len(r_fits) - 1:
                ax.set_xlabel("mean_spread", fontsize=9)
                ax.set_xticks(pos)
                ax.set_xticklabels([f"{x:g}" for x in xs], rotation=60, fontsize=7,
                                   ha="right", rotation_mode="anchor")
            ax.grid(axis="y", lw=0.4, alpha=0.5)
            ax.spines[["top", "right"]].set_visible(False)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8.5, frameon=False, loc="lower center", ncol=3)
    if title:
        fig.suptitle("Pooling raw samples across contexts: true rank 10, "
                     "decomposed at $r_{fit}$ = 10, 15, 20, 25", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_stem}.{ext}", dpi=200)
    plt.close(fig)


def main():
    df = pd.read_csv(RESULTS)
    S = summarize(df)
    S.to_csv(os.path.join(HERE, "results", "context_pooling_summary.csv"), index=False)
    os.makedirs(FIGURES, exist_ok=True)
    plot(S, os.path.join(FIGURES, "context_pooling"))
    plot(S[S.r_fit == 10], os.path.join(FIGURES, "context_pooling_rfit10"), title=False)
    print(f"{df.trial.nunique()} trials; points per cell:",
          S.n_trials.unique().tolist())


if __name__ == "__main__":
    main()
