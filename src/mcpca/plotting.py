"""Heatmaps of the MCPCA factors A (components) and B (context loadings)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


def plot_A(A, ax=None):
    """Heatmap of the p x r component matrix A, centred at 0. Returns the Axes."""
    if ax is None:
        _, ax = plt.subplots()
    ax.imshow(A, cmap="seismic", norm=TwoSlopeNorm(vcenter=0), aspect="auto")
    ax.set_xticks(np.arange(A.shape[1]), [rf"$a_{{{i+1}}}$" for i in range(A.shape[1])], fontsize=8)
    ax.set_title("Heatmap of MCPC matrix A")
    return ax


def plot_B(B, ax=None):
    """Heatmap of the k x r context-loading matrix B, centred at 0. Returns the Axes."""
    if ax is None:
        _, ax = plt.subplots()
    ax.imshow(B, cmap="seismic", norm=TwoSlopeNorm(vcenter=0))
    ax.set_xticks(np.arange(B.shape[1]), [rf"$b_{{{i+1}}}$" for i in range(B.shape[1])], fontsize=8)
    ax.set_yticks(np.arange(B.shape[0]), [rf"$X_{{{i+1}}}$" for i in range(B.shape[0])], fontsize=12)
    ax.set_title("Heatmap of context loading matrix B")
    return ax
