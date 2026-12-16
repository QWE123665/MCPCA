"""MNIST figure panels.

Main figure
  panelE.png          context loadings B (heatmap, columns sorted by total loading) and the
                      background, digit 0, digit 1, digit 2 components, linked to their columns
  panelF.png          ground truth under each panel-E image: mean background image and the
                      three averaged digits
  panelG_<METHOD>.png digit 0/1/2 components recovered by FFDIAG, NLS, PCA-STACK, QRJ1D, HOGSVD
Supplementary figure S2
  S2_panelD.png       four example images from each context (rows: background, 0+2, 1+2)
  S2_panelE.png       digit 0/1/2 components of Jennrich, MINF, ALS, SVD, PCA-C, PCA-SVD
                      (row-major pairs: Jennrich | MINF, ALS | SVD, PCA-C | PCA-SVD)

A method's component for digit d is its column with the largest |cosine| to the averaged
digit d, with sign flipped to correlate positively with it.

Inputs: data/*.npy, results/mnist_rank18.npz and comparison_methods/result_*.mat, written by
mnist_mcpca_rank18.ipynb and comparison_methods/run_comparison_methods.m.
usage: python make_figures.py   -> outputs/*.png and *.pdf
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from scipy.io import loadmat

from make_data import load_mnist_train

HERE = Path(__file__).resolve().parent
DATA, CMP, OUT = HERE / "data", HERE / "comparison_methods", HERE / "outputs"
OUT.mkdir(exist_ok=True)
RANK = 18
DIGITS = (0, 1, 2)
GAMMA = 0.7                     # PowerNorm gamma of the panel-E heatmap
WIDTH = 5.4                     # panel E/F canvas width (inches)
ASPECT = 3399666 / 1618488                 # panel E canvas width / height
X0, WH = 0.20, 0.78             # panel E heatmap left edge and width (canvas fractions)
IMG_H = 0.32                    # panel E image height (fraction of canvas height)
PANEL_G = [("FFDIAG", "ffdiag_nonortho"), ("NLS", "tensorlab_nls"), ("PCA-STACK", "pca_stack"),
           ("QRJ1D", "qrj1d"), ("HOGSVD", "hogsvd")]
S2_E = [("Jennrich", "jennrich"), ("MINF", "tensorlab_minf"), ("ALS", "tensorlab_als"),
        ("SVD", "svd"), ("PCA-C", "pca_c"), ("PCA-SVD", "pca_svd")]


def patternimage(v):
    return (v - v.min()).reshape(28, 28)


def show(ax, v, interpolation="bicubic"):
    ax.imshow(patternimage(v), cmap="gray", interpolation=interpolation)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(1.0)


def save(fig, name, **kw):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=220, transparent=True, **kw)
    plt.close(fig)
    print("wrote", name)


def digit_templates():
    """Mean of each digit's strength-scaled images, using the same draws as make_data.py."""
    X_train, y_train = load_mnist_train()
    np.random.seed(0)
    idx = {d: np.random.choice(np.where(y_train == d)[0], n, replace=True)
           for d, n in zip(DIGITS, (10000, 10000, 20000))}
    strength = np.random.uniform(0, 1, (4, 10000))
    rows = {0: 0, 1: 2, 2: 3}
    return {d: (X_train[idx[d][:10000]] * strength[rows[d]][:, None, None]).mean(axis=0).ravel() / 255
            for d in DIGITS}


TEMPL = digit_templates()


def digit_component(A, d):
    An = A / np.linalg.norm(A, axis=0, keepdims=True)
    j = int(np.argmax(np.abs(An.T @ (TEMPL[d] / np.linalg.norm(TEMPL[d])))))
    v = A[:, j]
    return j, (v if np.corrcoef(v, TEMPL[d])[0, 1] >= 0 else -v)


def load_result(name):
    return loadmat(CMP / f"result_{name}.mat")["A"]


# ------------------------------------------------------------------ data and MCPCA result
contexts = [np.load(DATA / f"{c}.npy").reshape(-1, 784)
            for c in ("background", "foreground_0_2", "foreground_1_2")]
res = np.load(HERE / "results" / "mnist_rank18.npz")
A, B = res["A"], res["B"]
order = np.argsort(-np.abs(B).sum(axis=0), kind="stable").tolist()
Bn = B / B.max(axis=1, keepdims=True)
bg_col = order[0]
bg_mean = contexts[0].mean(axis=0)
v_bg = A[:, bg_col] if np.corrcoef(A[:, bg_col], bg_mean)[0, 1] >= 0 else -A[:, bg_col]
items = [("background", v_bg, bg_col, bg_mean)]
for d in DIGITS:
    j, v = digit_component(A, d)
    items.append((f"digit {d}", v, j, TEMPL[d]))
centers = [X0 + WH * (i + 0.5) / len(items) for i in range(len(items))]
img_w = IMG_H * (WIDTH / ASPECT) / WIDTH            # square images, as a fraction of canvas width

# ------------------------------------------------------------------ main panel E
fig = plt.figure(figsize=(WIDTH, WIDTH / ASPECT))
ax = fig.add_axes([X0, 0.62, WH, 0.30])
ax.imshow(Bn[:, order], cmap="Reds", aspect="equal", norm=PowerNorm(gamma=GAMMA, vmin=0, vmax=1))
ax.set_yticks(range(3)); ax.set_yticklabels([f"Context {i + 1}" for i in range(3)], fontsize=10)
ax.set_xticks([])
for s in ax.spines.values():
    s.set_linewidth(1.6)
ax.set_title(f"Factors (rank {RANK})", fontsize=11, pad=4)
for (_, v, col, _), cx in zip(items, centers):
    show(fig.add_axes([cx - img_w / 2, 0.05, img_w, IMG_H]), v)
    colx = X0 + WH * (order.index(col) + 0.5) / RANK
    fig.add_artist(plt.Line2D([colx, cx], [0.62, 0.05 + IMG_H], color="k", lw=1.1,
                              transform=fig.transFigure))
save(fig, "panelE")

# ------------------------------------------------------------------ main panel F (aligned with panel E)
fig = plt.figure(figsize=(WIDTH, img_w * WIDTH * 1.1))
for (_, _, _, truth), cx in zip(items, centers):
    show(fig.add_axes([cx - img_w / 2, 0.05, img_w, 0.9]), truth)
save(fig, "panelF")

# ------------------------------------------------------------------ main panel G
for label, name in PANEL_G:
    Am = load_result(name)
    fig = plt.figure(figsize=(3.2, 1.15))
    for c, d in enumerate(DIGITS):
        show(fig.add_axes([c * 0.335 + 0.01, 0.02, 0.32, 0.96]), digit_component(Am, d)[1])
    save(fig, f"panelG_{label}", bbox_inches="tight")

# ------------------------------------------------------------------ S2 panel D
rng = np.random.default_rng(0)
fig, axes = plt.subplots(3, 4, figsize=(4.6, 3.45))
for row, x in enumerate(contexts):
    for ax, i in zip(axes[row], rng.choice(len(x), 4, replace=False)):
        show(ax, x[i], interpolation="nearest")
fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02, wspace=0.1, hspace=0.1)
save(fig, "S2_panelD")

# ------------------------------------------------------------------ S2 panel E
pairs = [S2_E[i:i + 2] for i in range(0, len(S2_E), 2)]
fig = plt.figure(figsize=(7.2, 0.95 * len(pairs)))
row_h, gap = 1.0 / len(pairs), 0.05
block_w = (1.0 - gap) / 2
thumb_w = (block_w - 2 * 0.0005) / 3
for r, pair in enumerate(pairs):
    y0 = 1.0 - (r + 1) * row_h
    for b, (_, name) in enumerate(pair):
        Am = load_result(name)
        for c, d in enumerate(DIGITS):
            x0 = b * (block_w + gap) + c * (thumb_w + 0.0005)
            show(fig.add_axes([x0, y0 + 0.06 * row_h, thumb_w, 0.88 * row_h]), digit_component(Am, d)[1])
save(fig, "S2_panelE", bbox_inches="tight")
