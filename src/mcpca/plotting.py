"""Heatmap of the MCPCA context loadings B, in the style of the paper's figures."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

_CELL_IN = 0.3          # cell size in inches when plot_B makes the figure
_NORMALIZE = (None, "component", "context", "zscore")


def plot_B(B, normalize=None, vmin=None, vmax=None, sort=False, ax=None, colorbar=True):
    """Heatmap of the k x r context-loading matrix B: contexts as rows, components as columns.

    Drawn on matplotlib's white-to-red "Reds" scale with square cells, as in
    the paper's figures.

    Parameters
    ----------
    B : (k, r) array or pandas DataFrame
        Loadings, e.g. model.loadings_. A DataFrame's index and columns label
        the contexts and components; otherwise components are numbered 1..r
        in the order of B's columns.
    normalize : {None, "component", "context", "zscore"}
        None (default) draws the loadings as they are. "component" divides
        each column by its largest loading, so each component's strongest
        context is 1. "context" divides each row by its largest loading.
        "zscore" standardizes each column (subtract its mean, divide by its
        standard deviation), showing which contexts load above or below
        average on each component.
    vmin, vmax : float, optional
        Values drawn white and darkest red; values outside are clipped to the
        ends. Defaults: 0 and the largest value (1 when scaled by
        "component" or "context"); for "zscore", the smallest and largest
        z-score.
    sort : bool
        Order components by total loading (column sums of B), largest first.
    ax : matplotlib Axes, optional
        Axes to draw into; a new figure is made if None.
    colorbar : bool
        Add a colorbar.

    Returns the Axes.
    """
    if normalize not in _NORMALIZE:
        raise ValueError(f"normalize must be one of {_NORMALIZE}, got {normalize!r}")
    contexts = getattr(B, "index", None)
    values = np.asarray(B, dtype=float)
    k, r = values.shape
    components = list(getattr(B, "columns", range(1, r + 1)))

    if sort:
        order = np.argsort(-values.sum(axis=0), kind="stable")
        values = values[:, order]
        components = [components[j] for j in order]

    if normalize in ("component", "context"):
        scale = values.max(axis=0 if normalize == "component" else 1, keepdims=True)
        values = values / np.where(scale > 0, scale, 1.0)
    elif normalize == "zscore":
        sd = values.std(axis=0, ddof=1, keepdims=True)
        values = (values - values.mean(axis=0, keepdims=True)) / np.where(sd > 0, sd, 1.0)

    if vmin is None:
        vmin = values.min() if normalize == "zscore" else 0.0
    if vmax is None:
        vmax = 1.0 if normalize in ("component", "context") else values.max()

    if ax is None:
        _, ax = plt.subplots(figsize=(_CELL_IN * r + 2.0, _CELL_IN * k + 1.0))
    image = ax.imshow(values, cmap="Reds", vmin=vmin, vmax=vmax, aspect="equal", interpolation="nearest")
    for side in ax.spines.values():
        side.set_linewidth(1.5)

    ax.set_xticks(np.arange(r), components)
    ax.set_yticks(np.arange(k), list(contexts) if contexts is not None
                  else [f"Context {i}" for i in range(1, k + 1)])
    ax.tick_params(axis="x", length=0, labelsize=8)
    ax.tick_params(axis="y", labelsize=10)
    ax.set_xlabel("component")

    if colorbar:
        # same height as the heatmap, about half a cell wide, one cell to the right
        cax = ax.inset_axes([1 + 0.6 / r, 0, 0.5 / r, 1])
        cbar = ax.figure.colorbar(image, cax=cax)
        cbar.locator = MaxNLocator(nbins=4)
        cbar.update_ticks()
        cbar.ax.tick_params(labelsize=8)
        label = {None: "loading", "component": "scaled loading", "context": "scaled loading",
                 "zscore": "z-score"}[normalize]
        cbar.set_label(label, fontsize=9)
    return ax
