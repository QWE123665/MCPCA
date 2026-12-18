"""Heatmap of the MCPCA context loadings B, in the style of the paper's figures."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

_CELL_IN = 0.3          # cell size in inches when plot_B makes the figure


def plot_B(B, normalize=None, ax=None, colorbar=True):
    """Heatmap of the k x r context-loading matrix B: contexts as rows, components as columns.

    B is nonnegative, so it is drawn on matplotlib's white-to-red "Reds" scale
    from 0, with square cells, as in the paper's figures.

    Parameters
    ----------
    B : (k, r) array or pandas DataFrame
        Loadings, e.g. model.loadings_. A DataFrame's index and columns label
        the contexts and components.
    normalize : {None, "component", "context"}
        None (default) draws the loadings as they are. "component" divides
        each column by its largest loading, so each component's strongest
        context is 1 and components are comparable. "context" divides each
        row by its largest loading.
    ax : matplotlib Axes, optional
        Axes to draw into; a new figure is made if None.
    colorbar : bool
        Add a colorbar ("scaled loading" when normalized).

    Returns the Axes.
    """
    contexts = getattr(B, "index", None)
    components = getattr(B, "columns", None)
    values = np.asarray(B, dtype=float)
    if normalize == "component":
        scale = values.max(axis=0, keepdims=True)
    elif normalize == "context":
        scale = values.max(axis=1, keepdims=True)
    elif normalize is None:
        scale = np.ones((1, 1))
    else:
        raise ValueError(f"normalize must be 'component', 'context' or None, got {normalize!r}")
    values = values / np.where(scale > 0, scale, 1.0)
    k, r = values.shape

    if ax is None:
        _, ax = plt.subplots(figsize=(_CELL_IN * r + 2.0, _CELL_IN * k + 1.0))
    vmax = 1.0 if normalize else values.max()
    mesh = ax.imshow(values, cmap="Reds", vmin=0, vmax=vmax, aspect="equal", interpolation="nearest")
    for side in ax.spines.values():
        side.set_linewidth(1.5)

    ax.set_xticks(np.arange(r), list(components) if components is not None else np.arange(1, r + 1))
    ax.set_yticks(np.arange(k), list(contexts) if contexts is not None
                  else [f"Context {i}" for i in range(1, k + 1)])
    ax.tick_params(axis="x", length=0, labelsize=8)
    ax.tick_params(axis="y", labelsize=10)
    ax.set_xlabel("component")

    if colorbar:
        # same height as the heatmap, about half a cell wide, one cell to the right
        cax = ax.inset_axes([1 + 0.6 / r, 0, 0.5 / r, 1])
        cbar = ax.figure.colorbar(mesh, cax=cax)
        if normalize:
            cbar.set_ticks([0, 0.5, 1])
        else:
            cbar.locator = MaxNLocator(nbins=3)
            cbar.update_ticks()
        cbar.ax.tick_params(labelsize=8)
        cbar.set_label("loading" if normalize is None else "scaled loading", fontsize=9)
    return ax
