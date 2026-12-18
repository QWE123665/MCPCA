"""Nonnegative least squares for the context loadings B."""
import numpy as np
from scipy.optimize import nnls


# Solves nnls(A_kr, T[:,:,i].flatten()) for every context i by reusing
# one Cholesky factorization of A_kr's (r x r) Gram matrix across all n
# right-hand sides, instead of re-digesting the full (m^2, r) matrix n
# separate times. Exact: minimizing ||Ax-b||^2 over x>=0 is the same
# problem as minimizing ||L^T x - y||^2 for L = chol(A^T A), y = L^-1
# A^T b. Cuts the NNLS step from O(m^2 n r^2) to O(m^2 r^2 + m^2 n r).
# Falls back to the direct per-context call if the (ridge-stabilized)
# Gram matrix isn't safely positive-definite.
def nnls_batch(A_kr, T, r, n):
    AtA = A_kr.T @ A_kr
    eps = 1e-10 * np.trace(AtA) / r
    try:
        L = np.linalg.cholesky(AtA + eps * np.eye(r))
    except np.linalg.LinAlgError:
        L = None

    B_nnls = np.zeros((n, r))
    for i in range(n):
        T_slice = T[:, :, i].flatten()
        if L is not None:
            y = np.linalg.solve(L, A_kr.T @ T_slice)
            b_i, _ = nnls(L.T, y)
        else:
            b_i, _ = nnls(A_kr, T_slice)
        B_nnls[i, :] = b_i
    return B_nnls
