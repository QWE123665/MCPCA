from __future__ import annotations

from typing import Optional, Sequence, List

import numpy as np

from .MCPCA_core import cov_tensor, fit_tensor


class MCPCA:
    """
    sklearn-style wrapper for MCPCA.

    Parameters
    ----------
    n_components : int
        Rank r. To pick it, see mcpca.run_rank_selection and
        mcpca.robustness_scores.
    random_state : int, numpy Generator or None
        Seed for the random initializations in spm_21sym. Uses its own
        generator, so numpy's global random state is left untouched. None
        draws from numpy's global random state.
    verbose : bool
        Print time estimates and a progress bar while fitting.
    """

    def __init__(
        self,
        n_components: int,
        random_state=None,
        verbose: bool = False,
    ) -> None:
        self.n_components = n_components
        self.random_state = random_state
        self.verbose = verbose

        # learned attributes (sklearn-style)
        self.components_: Optional[np.ndarray] = None
        self.loadings_: Optional[np.ndarray] = None
        self.means_: Optional[List[np.ndarray]] = None
        self.n_components_: Optional[int] = None
        self.n_features_in_: Optional[int] = None
        self.n_contexts_in_: Optional[int] = None
        self.T: Optional[np.ndarray] = None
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
    def fit(self, X_list: Sequence[np.ndarray], store_tensor: bool = False) -> "MCPCA":
        """
        Fit MCPCA on a list of contexts (datasets), each of shape (n_i, p).

        Stores:
        - components_ : A (p, r)
        - loadings_   : B (k, r)
        """
        X_list = self._validate_df_list(X_list)
        self.means_ = [X.mean(axis=0, keepdims=True) for X in X_list]

        T = cov_tensor(X_list)  # (p, p, k)
        if store_tensor:
            self.T = T
        p, _, k = T.shape

        r = int(self.n_components)
        self.r_ = r
        A, B = fit_tensor(T, r, verbose=self.verbose, random_state=self.random_state)
        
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
    ):
        """
        Project each dataset onto the learned components A, producing sample-level scores.

        For each context dataset X (n x p), returns Z = X @ pinv(A^T) (n x r),
        i.e. the least-squares coefficients in X ≈ Z A^T.

        Parameters
        ----------
        X_list : list of arrays, each (n_i, p)
        center : bool
            If True, subtract the per-context mean used during fit (if available),
            otherwise subtract the mean of the given X.
        return_list : bool
            If True, return a list [Z_1, ..., Z_k]. 
            If False, return a concatenated array Z and an array of context labels.

        Returns
        -------
        Zs : list of arrays or (Z, ctx)
        """
        if self.components_ is None:
            raise RuntimeError("Call fit() before transform().")
        X_list = self._validate_df_list(X_list)

        A = self.components_              # (p, r)
        pinv_AT = np.linalg.pinv(A.T)     # (p, r)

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
                # If you stored means_ in fit, use them; otherwise center by current mean
                if hasattr(self, "means_") and self.means_ is not None and i < len(self.means_):
                    Xc = X - self.means_[i]
                else:
                    Xc = X - X.mean(axis=0, keepdims=True)

            Z = Xc @ pinv_AT  # (n_i, r)
            Z_list.append(Z)

            if not return_list:
                ctx_list.append(np.full((X.shape[0],), i, dtype=int))

        if return_list:
            return Z_list
        else:
            Z_concat = np.vstack(Z_list)          # (sum n_i, r)
            ctx_concat = np.concatenate(ctx_list)  # (sum n_i,)
            return Z_concat, ctx_concat
    
    
    def fit_transform(self, X_list: Sequence[np.ndarray], center: bool = True, return_list: bool = True):
        self.fit(X_list)
        return self.transform(X_list, center=center, return_list=return_list)

    def get_params(self, deep: bool = True):
        # sklearn compatibility (optional)
        return {
            "n_components": self.n_components,
            "random_state": self.random_state,
            "verbose": self.verbose,
        }

    def set_params(self, **params):
        # sklearn compatibility (optional)
        for k, v in params.items():
            setattr(self, k, v)
        return self
