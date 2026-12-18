"""Multi-context principal component analysis (MCPCA).

Main entry points:
- MCPCA: sklearn-style model fit on a list of per-context datasets.
- fit_tensor: decompose a p x p x k covariance stack into A and B.
- fit_covariance: the same, from a list of p x p covariance matrices.
- cov_tensor: stack per-context sample covariances into that tensor.
- run_rank_selection, robustness_scores: choose the rank.
- similarity_measures: match and compare two sets of components (Ascore).
- plot_B: heatmap of the context loadings.
- pca_reduce: shared PCA preprocessing; keeps the basis to map results back.

Submodules: MCPCA_core, rank_selection, plotting, preprocessing, estimate_time. Modules
starting with an underscore (_spm, _nnls, _utils, _compile) are internal.
"""

from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("mcpca")
except PackageNotFoundError:
    __version__ = "0.1.0"

from . import MCPCA_core, estimate_time, plotting, preprocessing, rank_selection
from .MCPCA_class import MCPCA
from .MCPCA_core import cov_tensor, fit_covariance, fit_tensor, similarity_measures
from .plotting import plot_B
from .preprocessing import PCAReduction, pca_reduce
from .rank_selection import robustness_scores, run_rank_selection

__all__ = [
    "MCPCA",
    "fit_tensor",
    "fit_covariance",
    "cov_tensor",
    "similarity_measures",
    "run_rank_selection",
    "robustness_scores",
    "plot_B",
    "pca_reduce",
    "PCAReduction",
    "MCPCA_core",
    "rank_selection",
    "plotting",
    "preprocessing",
    "estimate_time",
    "__version__",
]
