"""
Shared pieces of the scalability benchmark: a synthetic noisy rank-r tensor,
a timed MCPCA decomposition, and its reconstruction error.

The timed decomposition is the two steps of `mcpca.MCPCA_decompose(T, r)`
with its defaults: `spm_21sym` (t_svd) and the batched NNLS fit of B
(t_nnls), timed separately.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from mcpca.SPM21 import spm_21sym  # noqa: E402
from mcpca.MCPCA_core import _nnls_batch  # noqa: E402
from mcpca.myutils import khatri_rao_power  # noqa: E402


def make_tensor(p, k, r, rng, noise_rel):
    """p x p x k tensor T_i = A diag(B_i) A^T plus symmetric Gaussian noise.

    A ~ N(0,1) (p x r), B ~ |N(0,1)| (k x r, non-negative for NNLS). The noise
    N (symmetrized in the first two modes) is scaled so that
    ||noise|| = noise_rel * ||T||.
    """
    A = rng.standard_normal((p, r))
    B = np.abs(rng.standard_normal((k, r)))
    T = np.dot(khatri_rao_power(A, 2), B.T).reshape(p, p, k)
    N = rng.standard_normal((p, p, k))
    N = N + N.transpose(1, 0, 2)
    T = T + noise_rel * np.linalg.norm(T) / np.linalg.norm(N) * N
    return T


def decompose_timed(T, r):
    """Return (A, B, t_svd, t_nnls): spm_21sym, then NNLS for B, each timed.
    spm_21sym draws from numpy's global random state."""
    p = T.shape[0]
    n = T.shape[2]

    t0 = time.perf_counter()
    A, _ = spm_21sym(T, r)
    t_svd = time.perf_counter() - t0

    A_kr = (A.reshape((-1, 1, r)) * A.reshape((1, -1, r))).reshape(p * p, r)
    t0 = time.perf_counter()
    B = _nnls_batch(A_kr, T, r, n)
    t_nnls = time.perf_counter() - t0

    return A, B, t_svd, t_nnls


def relative_error(T, A, B):
    """||T_hat - T|| / ||T|| with T_hat_i = A diag(B_i) A^T, one context at a
    time so the full p^2 x k reconstruction is never held in memory."""
    p = T.shape[0]
    r = A.shape[1]
    AAt = A.reshape((p, 1, r)) * A.reshape((1, p, r))
    num_sq = 0.0
    den_sq = 0.0
    for i in range(T.shape[2]):
        diff = AAt @ B[i] - T[:, :, i]
        num_sq += np.dot(diff.ravel(), diff.ravel())
        den_sq += np.dot(T[:, :, i].ravel(), T[:, :, i].ravel())
    return np.sqrt(num_sq / den_sq)
