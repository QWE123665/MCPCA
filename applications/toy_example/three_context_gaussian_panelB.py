"""Panel B of Figure 1 (Data / Data + PCs / Data + MCPCs) with Gaussian-sampled contexts.

Each context c is drawn from N(mean_c, A0 diag(B0_c) A0^T + sigma^2 I), i.e. exactly the
MCPCA generative model. Colors are taken from the tensor schematic (purple / orange / green).

Run from anywhere:  python applications/toy_example/three_context_gaussian_panelB.py
"""
from pathlib import Path
import os, sys, tempfile
os.environ.setdefault('MPLCONFIGDIR', os.path.join(tempfile.gettempdir(), 'mcpca_toy_matplotlib'))
os.environ.setdefault('NUMBA_CACHE_DIR', os.path.join(tempfile.gettempdir(), 'mcpca_toy_numba'))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import mcpca

OUTPUT = Path(__file__).resolve().parent / 'outputs'
OUTPUT.mkdir(exist_ok=True)

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.titlesize': 15,
                     'axes.linewidth': 0.7, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})

# ---------------------------------------------------------------- simulation
SEED, N, NOISE_VAR = 17, 300, 0.04
angles = np.deg2rad([-55., -5.])
A_true = np.vstack([np.cos(angles), np.sin(angles)])            # columns = true MCPC directions
B_true = np.array([[3.4, 0.], [0., 2.0], [1.7, 1.0]])           # signal variance per context
means = np.array([[-3.7, -2.7], [3.7, -1.05], [-.8, 3.5]])
names = ['Context 1', 'Context 2', 'Context 3']
# Pastel palette sampled from the tensor schematic (purple / orange / green).
colors = ['#A185C5', '#EFBE7B', '#A4CB8C']

rng = np.random.default_rng(SEED)
X = []
for mean, b in zip(means, B_true):
    cov = A_true @ np.diag(b) @ A_true.T + NOISE_VAR * np.eye(2)
    X.append(rng.multivariate_normal(mean, cov, size=N))

# ---------------------------------------------------------------- fits
np.random.seed(SEED)
T = mcpca.cov_tensor(X)
A, B = mcpca.fit_tensor(T, 2, verbose=False)
s = np.linalg.norm(A, axis=0); A, B = A / s, B * s**2
r, c = linear_sum_assignment(-np.abs(A_true.T @ A)); A = A[:, c[np.argsort(r)]]
A *= np.where(np.sum(A * A_true, axis=0) >= 0, 1., -1.)
print('MCPC cosines with truth:', np.abs(np.sum(A * A_true, axis=0)).round(4))

def pca(x):
    vals, vecs = np.linalg.eigh(np.cov(x, rowvar=False))
    o = np.argsort(vals)[::-1]; vecs = vecs[:, o] * np.where(vecs[0, o] >= 0, 1., -1.)
    return x.mean(0), vecs, vals[o]
indiv = [pca(x) for x in X]
pooled = pca(np.concatenate(X))

# ---------------------------------------------------------------- figure
fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.2), facecolor='white')
fig.subplots_adjust(left=.05, right=.99, bottom=.14, top=.86, wspace=.2)
LEN, W0, W1 = 1.9, .5, 3.5

def arrow(ax, ctr, d, color, lw):
    ax.add_patch(FancyArrowPatch(ctr - LEN * d, ctr + LEN * d, arrowstyle='<->', mutation_scale=10,
                 linewidth=lw, color=color, zorder=5, shrinkA=0, shrinkB=0))

for k, ax in enumerate(axes):
    for x, col in zip(X, colors):
        ax.scatter(x[:, 0], x[:, 1], s=16, color=col, alpha=.85, edgecolors='none', rasterized=True)
    ax.set(xlim=(-6, 6), ylim=(-6, 6), xlabel='Variable 1', ylabel='Variable 2',
           xticks=range(-6, 7, 2), yticks=range(-6, 7, 2))
    ax.set_aspect('equal', adjustable='box'); ax.tick_params(length=3, labelsize=9)
    ax.set_title(['Data', 'Data + PCs', 'Data + MCPCs'][k], pad=12)
axes[0].legend(handles=[Line2D([], [], marker='o', ls='', color=c, label=n, markersize=6)
               for c, n in zip(colors, names)], loc='upper right', fontsize=10)

for mean, vecs, vals in indiv:                      # per-context PCs (darkened context color)
    i = int(np.argmin(np.linalg.norm(means - mean, axis=1)))
    dark = tuple(.65 * v for v in to_rgb(colors[i]))
    for j in range(2):
        arrow(axes[1], mean, vecs[:, j], dark, W0 + W1 * vals[j] / vals.sum())
mean, vecs, vals = pooled                           # pooled PCs
for j in range(2):
    arrow(axes[1], mean, vecs[:, j], '#424242', W0 + W1 * vals[j] / vals.sum())
    axes[1].annotate(f'PC{j+1}', mean + (LEN + .12) * vecs[:, j], xytext=(3, 4),
                     textcoords='offset points', fontsize=9, color='#333333')
for j in range(2):                                  # shared MCPCs at pooled center
    arrow(axes[2], pooled[0], A[:, j], '#111111', W0 + W1 * .5)
    axes[2].annotate(f'MCPC{j+1}', pooled[0] + (LEN + .12) * A[:, j], xytext=(4, 0),
                     textcoords='offset points', fontsize=10, fontweight='bold')

for ext in ['png', 'pdf']:
    fig.savefig(OUTPUT / f'three_context_gaussian_panelB.{ext}', dpi=300, facecolor='white')
print('saved to', OUTPUT)
