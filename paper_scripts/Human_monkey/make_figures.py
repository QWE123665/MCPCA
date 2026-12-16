"""Supplementary figure 4, panels A-F (human and monkey MTG tree recovery).

  S4_panelA   true primate tree
  S4_panelB   tree from PC means (all 1000 PCs)
  S4_panelC   tree from PC variances (all 1000 PCs)
  S4_panelD   topological disagreement vs MCPCA rank and vs #PCs of the flattened-covariance baseline
  S4_panelE   topological disagreement vs #PCs, PC-mean baseline
  S4_panelF   topological disagreement vs #PCs, PC-variance baseline

Inputs: results/tree_scores.json and results/pc_features.npz, written by human_monkey.ipynb.
usage: python make_figures.py   -> outputs/*.png and *.pdf
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist, squareform

HERE = Path(__file__).resolve().parent
RESULTS, OUT = HERE / "results", HERE / "outputs"
OUT.mkdir(exist_ok=True)
BLUE, ORANGE = "#1f77b4", "#ff7f0e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
                     "axes.titleweight": "bold", "pdf.fonttype": 42})

scores = json.loads((RESULTS / "tree_scores.json").read_text())
features = np.load(RESULTS / "pc_features.npz")
SPECIES = scores["species"]
D_TRUE = np.array([[0, 6, 8, 40, 25],
                   [6, 0, 8, 40, 25],
                   [8, 8, 0, 40, 25],
                   [40, 40, 40, 0, 40],
                   [25, 25, 25, 40, 0]], dtype=float)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=220, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print("wrote", name)


def tree_panel(L, title, name):
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    dendrogram(L, labels=SPECIES, leaf_rotation=-45, color_threshold=0, above_threshold_color="black", ax=ax)
    for label in ax.get_xticklabels():
        label.set_ha("left")
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title)
    save(fig, name)


def curve_panel(series, title, xlabel, name, marks=()):
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for x, y, color, label in series:
        ax.step(x, y, where="post", color=color, lw=1.6, label=label)
    for x, color in marks:
        ax.text(x, 0.05, str(x), color=color, ha="center", va="bottom", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(1, 1000)
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    ax.set_ylim(0, 3.1)
    ax.set_yticks(range(4))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Topological disagreement")
    ax.spines[["top", "right"]].set_visible(False)
    if any(s[3] for s in series):
        ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title(title)
    save(fig, name)


tree_panel(linkage(squareform(D_TRUE), method="complete"), "Correct tree", "S4_panelA")
tree_panel(linkage(pdist(features["means"]), method="complete"), "Mean PCs", "S4_panelB")
tree_panel(linkage(pdist(features["variances"]), method="complete"), "PC variance", "S4_panelC")

ranks, pcs = scores["ranks"], scores["pcs"]
first_mcpca = ranks[scores["mcpca"].index(0)]
first_cov = pcs[scores["cov"].index(0)]
curve_panel([(ranks, scores["mcpca"], BLUE, "MCPCA"), (pcs, scores["cov"], ORANGE, "PC covariance")],
            "MCPCA and PC covariance", "Rank/#PC", "S4_panelD",
            marks=[(first_mcpca, BLUE), (first_cov, ORANGE)])
curve_panel([(pcs, scores["mean"], BLUE, None)], "Mean PCs", "#PC", "S4_panelE")
curve_panel([(pcs, scores["var"], BLUE, None)], "PC variance", "#PC", "S4_panelF")
