"""PCA preprocessing: reduce every context to one shared principal-component space.

All contexts' samples are stacked and one PCA is fit to them (pooled mean, no
scaling). Each context is then expressed in that shared PC space, where MCPCA
is run. The PCA basis is kept, so MCPCA components found in PC space can be
mapped back to the original features.

    pre = mcpca.pca_reduce(X_list, n_components=1000, random_state=418)
    T = mcpca.cov_tensor(pre.scores)                    # choose the rank on this tensor
    model = mcpca.MCPCA(n_components=r, pca=pre).fit(X_list)
    model.components_                                   # (n_features, r)
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA


class PCAReduction:
    """A fitted shared PCA and the contexts' scores in its space.

    Attributes
    ----------
    components : (n_pcs, n_features) array
        PCA basis, rows orthonormal (scikit-learn's ``components_``).
    mean : (n_features,) array
        Pooled mean subtracted before projecting.
    explained_variance_ratio : (n_pcs,) array
        Fraction of the pooled variance explained by each PC.
    scores : list of (n_i, n_pcs) arrays, or None
        Each context's samples in PC space, in the order given. None after
        ``load``, which restores only the basis.

    ``scores`` are the projection of the samples onto ``components``, so they
    equal ``transform`` of the same samples, and MCPCA(..., pca=this) fits on
    exactly these scores.

    Results are mapped back with ``to_features``: MCPCA components are
    directions, so no mean is added.
    """

    def __init__(self, components, mean, explained_variance_ratio, scores=None):
        self.components = np.asarray(components)
        self.mean = np.asarray(mean)
        self.explained_variance_ratio = np.asarray(explained_variance_ratio)
        self.scores = scores

    @property
    def n_pcs(self):
        return self.components.shape[0]

    @property
    def n_features(self):
        return self.components.shape[1]

    def transform(self, X_list):
        """Project new per-context samples, each (n_i, n_features), into the PC space.

        X_list is a list with one array per context; returns a list of
        (n_i, n_pcs) arrays.
        """
        if isinstance(X_list, np.ndarray):
            raise TypeError("X_list must be a list of arrays, one per context; "
                            "for a single context pass [X].")
        return [(np.asarray(X) - self.mean) @ self.components.T for X in X_list]

    def to_features(self, A):
        """Map MCPCA components from PC space (n_pcs x r) to feature space (n_features x r).

        The PCA basis has orthonormal rows, so unit-norm columns stay unit norm,
        and loadings B are unchanged.
        """
        A = np.asarray(A)
        if A.shape[0] != self.n_pcs:
            raise ValueError(f"A has {A.shape[0]} rows; expected n_pcs = {self.n_pcs}.")
        return self.components.T @ A

    def save(self, path):
        """Save the PCA basis (components, mean, explained variance) to a .npz file."""
        np.savez(path, components=self.components, mean=self.mean,
                 explained_variance_ratio=self.explained_variance_ratio)

    @classmethod
    def load(cls, path):
        """Load a basis written by ``save``. ``scores`` is None."""
        with np.load(path) as f:
            return cls(f["components"], f["mean"], f["explained_variance_ratio"])


def pca_reduce(X_list, n_components, random_state=None, fit_rows=None, **pca_kwargs):
    """Fit one PCA to all contexts' samples and express each context in it.

    Parameters
    ----------
    X_list : list of k arrays, each (n_i, n_features)
        The samples of each context, sharing the same features.
    n_components : int
        Number of principal components to keep.
    random_state : int or None
        Passed to scikit-learn's PCA, which uses a randomized solver for
        large inputs; fix it for reproducible PCs.
    fit_rows : array of int or None
        Rows of the stacked data (contexts in order) to fit the PCA on, e.g. a
        random subset when there are too many samples. All samples are then
        projected. None fits on all of them.
    **pca_kwargs
        Other arguments for sklearn.decomposition.PCA (e.g. svd_solver).

    Returns
    -------
    PCAReduction
        With ``scores`` (one (n_i, n_components) array per context, ready
        for MCPCA(...).fit), ``components``, ``mean`` and
        ``explained_variance_ratio``.
    """
    X_list = [np.asarray(X) for X in X_list]
    if len(X_list) == 0:
        raise ValueError("X_list is empty.")
    n_features = X_list[0].shape[1]
    for i, X in enumerate(X_list):
        if X.ndim != 2 or X.shape[1] != n_features:
            raise ValueError(f"X_list[{i}] has shape {X.shape}; expected (n_i, {n_features}).")

    stacked = np.vstack(X_list)
    pca = PCA(n_components=n_components, random_state=random_state, **pca_kwargs)
    pca.fit(stacked if fit_rows is None else stacked[np.asarray(fit_rows)])
    all_scores = pca.transform(stacked)   # exact projection onto the fitted basis

    splits = np.cumsum([len(X) for X in X_list])[:-1]
    return PCAReduction(pca.components_, pca.mean_, pca.explained_variance_ratio_,
                        scores=np.split(all_scores, splits))
