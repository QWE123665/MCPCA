from __future__ import annotations

from typing import Optional, Sequence, List

import numpy as np

from .MCPCA_core import check_tensor, cov_tensor, fit_tensor, stack_covariances

INPUTS = ("data", "covariance", "tensor")


class MCPCA:
    """
    sklearn-style wrapper for MCPCA.

    Parameters
    ----------
    n_components : int
        Rank r. To pick it, see mcpca.run_rank_selection and
        mcpca.robustness_scores.
    input : {"data", "covariance", "tensor"}
        What fit() receives:
        - "data" (default): a list of k arrays, each (n_i, p), the samples of
          each context. Covariances are computed from them.
        - "covariance": a list of k symmetric (p, p) covariance matrices.
        - "tensor": one (p, p, k) array of stacked covariance matrices.
    pca : PCAReduction or None
        A PCA fitted with mcpca.pca_reduce, for high-dimensional data. fit()
        and transform() then take samples in the original features (input
        must be "data"); the model is fit in the PCA's space, and
        components_ is returned in the original features. None (default):
        no PCA.
    random_state : int, numpy Generator or None
        Seed for the random initializations in spm_21sym. Uses its own
        generator, so numpy's global random state is left untouched. None
        draws from numpy's global random state.
    verbose : bool
        Print time estimates and a progress bar while fitting (default True).
    """

    def __init__(
        self,
        n_components: int,
        input: str = "data",
        pca=None,
        random_state=None,
        verbose: bool = True,
    ) -> None:
        self.n_components = n_components
        self.input = input
        self.pca = pca
        self.random_state = random_state
        self.verbose = verbose

        # learned attributes (sklearn-style)
        self.components_: Optional[np.ndarray] = None
        self.components_pc_: Optional[np.ndarray] = None
        self.loadings_: Optional[np.ndarray] = None
        self.means_: Optional[List[np.ndarray]] = None
        self.n_components_: Optional[int] = None
        self.n_features_in_: Optional[int] = None
        self.n_contexts_in_: Optional[int] = None
        self.tensor_: Optional[np.ndarray] = None
        self.r_: Optional[int] = None
    # ----------------------------
    # Internal helpers
    # ----------------------------
    def _validate_df_list(self, X_list: Sequence[np.ndarray]) -> List[np.ndarray]:
        """Validate and normalize a list/tuple of context datasets.

        Accepts numpy arrays or list-of-lists and returns a list of 2D
        numpy arrays with a consistent number of features.
        """
        if not isinstance(X_list, (list, tuple)) or len(X_list) == 0:
            raise ValueError("X must be a non-empty list/tuple of arrays, one per context.")

        p = None
        out: List[np.ndarray] = []
        for i, X in enumerate(X_list):
            # Coerce list-of-lists or other array-likes to np.ndarray
            if isinstance(X, np.ndarray):
                X_arr = X
            else:
                X_arr = np.asarray(X)

            if X_arr.ndim != 2:
                raise ValueError(
                    f"X_list[{i}] must be 2D (n_samples, n_features). Got shape {X_arr.shape}."
                )

            if p is None:
                p = X_arr.shape[1]
            elif X_arr.shape[1] != p:
                raise ValueError(
                    "All contexts must share the same number of features. "
                    f"Got X_list[{i}].shape[1]={X_arr.shape[1]} vs {p}."
                )

            out.append(X_arr)

        return out

    # ----------------------------
    # Public API
    # ----------------------------
    def fit(self, X, store_tensor: bool = False) -> "MCPCA":
        """
        Fit MCPCA. X is what `input` says: per-context samples ("data"),
        per-context covariance matrices ("covariance") or a (p, p, k) stack
        ("tensor").

        Stores:
        - components_ : A (p, r), in the original features
        - loadings_   : B (k, r)
        - means_      : per-context means, for input="data" only (else None);
                        transform() uses them to center the same contexts.
        - tensor_     : the covariance tensor that was decomposed, if
                        store_tensor=True (in PC space when pca is set).
        - components_pc_ : with pca set, A in PC space (n_pcs, r), i.e. the
                        components before mapping back to the features.

        Returns the fitted model; read A and B from components_ and loadings_.
        """
        if self.pca is not None and self.input != "data":
            raise ValueError("pca= needs samples in the original features (input='data').")
        if self.input == "data":
            X_list = self._validate_df_list(X)
            self.means_ = [Xi.mean(axis=0, keepdims=True) for Xi in X_list]
            if self.pca is not None:
                if X_list[0].shape[1] != self.pca.n_features:
                    raise ValueError(f"X has {X_list[0].shape[1]} features; the PCA was fit on "
                                     f"{self.pca.n_features}.")
                X_list = self.pca.transform(X_list)   # samples in PC space
            T = cov_tensor(X_list)  # (p, p, k)
        elif self.input == "covariance":
            self.means_ = None
            T = stack_covariances(X)
        elif self.input == "tensor":
            self.means_ = None
            T = check_tensor(X)
        else:
            raise ValueError(f"input must be one of {INPUTS}, got {self.input!r}.")
        if store_tensor:
            self.tensor_ = T
        p, _, k = T.shape

        r = int(self.n_components)
        self.r_ = r
        A, B = fit_tensor(T, r, verbose=self.verbose, random_state=self.random_state)

        if self.pca is not None:
            self.components_pc_ = A
            A = self.pca.to_features(A)
            p = A.shape[0]
        self.components_ = A
        self.loadings_ = B
        self.n_components_ = r
        self.n_features_in_ = p
        self.n_contexts_in_ = k
        return self
    


    def transform(
        self,
        X_list: Sequence[np.ndarray],
        center: bool = True,
        return_list: bool = True,
        scores: str = "joint",
    ):
        """
        Score each sample on the learned components A (p x r, unit-norm columns).

        For each context dataset X (n x p), returns Z (n x r):
        - scores="joint" (default): Z = X @ pinv(A^T), the least-squares
          coefficients in X ~= Z A^T, all components fitted together. Where
          components overlap, shared signal is assigned to one of them.
        - scores="single": Z = X @ A, each component scored on its own (the
          projection onto it). Overlapping components share signal.
        The two agree when the components are orthogonal.

        Parameters
        ----------
        X_list : list of arrays, each (n_i, p)
        center : bool
            If True, subtract each context's mean. After fitting on samples
            (input="data") these are the means stored by fit; after fitting on
            covariances or a tensor, each dataset is centered by its own mean.
        return_list : bool
            If True, return a list [Z_1, ..., Z_k]. 
            If False, return a concatenated array Z and an array of context labels.
        scores : {"joint", "single"}
            How components are scored; see above.

        Returns
        -------
        Zs : list of arrays or (Z, ctx)
        """
        if self.components_ is None:
            raise RuntimeError("Call fit() before transform().")
        X_list = self._validate_df_list(X_list)

        A = self.components_              # (p, r)
        if scores == "joint":
            W = np.linalg.pinv(A.T)       # (p, r)
        elif scores == "single":
            W = A
        else:
            raise ValueError(f"scores must be 'joint' or 'single', got {scores!r}.")

        Z_list: List[np.ndarray] = []
        ctx_list: List[np.ndarray] = []

        for i, X in enumerate(X_list):
            if X.ndim != 2:
                raise ValueError(f"X_list[{i}] must be 2D, got shape {X.shape}.")
            if X.shape[1] != A.shape[0]:
                raise ValueError(
                    f"X_list[{i}] has p={X.shape[1]} features, but A has p={A.shape[0]}."
                )

            Xc = X
            if center:
                if hasattr(self, "means_") and self.means_ is not None and i < len(self.means_):
                    Xc = X - self.means_[i]
                else:
                    Xc = X - X.mean(axis=0, keepdims=True)

            Z = Xc @ W  # (n_i, r)
            Z_list.append(Z)

            if not return_list:
                ctx_list.append(np.full((X.shape[0],), i, dtype=int))

        if return_list:
            return Z_list
        else:
            Z_concat = np.vstack(Z_list)          # (sum n_i, r)
            ctx_concat = np.concatenate(ctx_list)  # (sum n_i,)
            return Z_concat, ctx_concat
    
    
    def fit_transform(self, X_list: Sequence[np.ndarray], center: bool = True, return_list: bool = True,
                      scores: str = "joint"):
        if self.input != "data":
            raise ValueError("fit_transform needs per-context samples (input='data'); with "
                             f"input={self.input!r}, call fit(...) and then transform(samples).")
        self.fit(X_list)
        return self.transform(X_list, center=center, return_list=return_list, scores=scores)

    def get_params(self, deep: bool = True):
        # sklearn compatibility (optional)
        return {
            "n_components": self.n_components,
            "input": self.input,
            "pca": self.pca,
            "random_state": self.random_state,
            "verbose": self.verbose,
        }

    def set_params(self, **params):
        # sklearn compatibility (optional)
        for k, v in params.items():
            setattr(self, k, v)
        return self
