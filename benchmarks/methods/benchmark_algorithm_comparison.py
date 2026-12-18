"""
MSPM (spm_21sym) vs. Jennrich, PCA/SVD-init, ALS, and NLS on the same
(2,1)-symmetric recovery problem the MSPM paper's own MATLAB test suite
uses (github.com/joaompereira/SPM, MATLAB/tests_mspm_paper/test_21_
orthogonal.m and test_21_nonorthogonal.m):

    T_i = A* diag(lambda * B*[i, :]) A*^T ,   i = 1, ..., k

recovering A* (n x r) from the stack T (n x n x k). "orthogonal" draws A*
then QR-orthogonalizes its columns (an orthonormal r-frame in R^n, r<=n);
"nonorthogonal" leaves A* as raw unit-norm Gaussian columns (no
orthogonality). Both use n=100, k=50, r=n-20=80, noise=1/100, matching the
MATLAB scripts' fixed-size, repeated-trial setup exactly.

Methods (Python; MATLAB Tensorlab isn't available on this machine, so
Jennrich and the SVD/PCA baseline are ported line-for-line from the
MATLAB source since they need no external toolbox, but ALS and NLS are
Python-native reimplementations of the same idea rather than literal
Tensorlab calls -- see each function's docstring for exactly how each
differs from its MATLAB counterpart):

  MSPM      spm_21sym (this repo).
  Jennrich  ported from algorithms/jennrich_21.m: simultaneous
            diagonalization of two random tensor contractions via eig.
  PCA/SVD   ported from algorithms/svd_ortho.m: top-r left singular
            vectors of T reshaped to n x (n*k) -- MSPM's own starting
            point, before power-method refinement.
  ALS       tensorly CP-ALS on the raw 3-way tensor (modes 1,2 not tied
            together), factors 1 and 2 averaged into one A post hoc.
            MATLAB's tensorlab_als.m instead runs Tensorlab's cpd_als
            with modes 1 and 2 *constrained equal* throughout (true
            INDSCAL-style ALS) -- ties are enforced only at the end
            here, not at every iteration, so this is a weaker baseline
            than the paper's, not an equivalent implementation.
  NLS       scipy.optimize.least_squares minimizing the direct
            reconstruction residual over (A, B) jointly, seeded from the
            SVD baseline. MATLAB's tensorlab_nls.m uses Tensorlab's
            constrained-CPD Gauss-Newton solver (ccpd_nls); this is a
            from-scratch Levenberg-Marquardt substitute solving the same
            objective, not a port of that solver.

Metric: ascore from the MATLAB helper_functions (greedy
column matching -- for each true column in order, pick the best-matching
still-unused estimated column by |cosine similarity|, sign-align, average)
-- computed with mcpca.similarity_measures (matching='greedy'), the paper's Ascore.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.linalg import pinv as scipy_pinv
from scipy.linalg import svd as scipy_svd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mcpca._spm import spm_21sym, partial_svd  # noqa: E402
from mcpca.MCPCA_core import similarity_measures  # noqa: E402
from mcpca._utils import khatri_rao_power  # noqa: E402


# ----------------------------------------------------------------------
# Ground truth, matching generate_lowrank_tensor.m + test_21_*.m exactly
# ----------------------------------------------------------------------

def generate_ground_truth(n, k, r, orthogonal, rng):
    """A* (n x r): unit-norm Gaussian columns, QR-orthogonalized into an
    orthonormal r-frame if orthogonal=True (test_21_orthogonal.m), left
    as-is otherwise (test_21_nonorthogonal.m). B* (k x r): unit-norm
    Gaussian columns. lambda: exp(2*U(0,1)-1), matching the MATLAB script.
    Returns A, B, lam, T where T[:,:,i] = A @ diag(lam*B[i,:]) @ A.T.
    """
    A = rng.standard_normal((n, r))
    A /= np.linalg.norm(A, axis=0, keepdims=True)
    if orthogonal:
        Q, _ = np.linalg.qr(A)
        A = Q[:, :r]

    B = rng.standard_normal((k, r))
    B /= np.linalg.norm(B, axis=0, keepdims=True)

    lam = np.exp(2 * rng.uniform(size=r) - 1)

    T = np.einsum("np,p,kp,mp->nmk", A, lam, B, A)
    return A, B, lam, T


def add_noise(T, noise_rel, rng):
    N = rng.standard_normal(T.shape)
    return T + noise_rel * np.linalg.norm(T) / np.linalg.norm(N) * N


# ----------------------------------------------------------------------
# Methods
# ----------------------------------------------------------------------

def solve_B(A, T):
    """Btranspose = pinv(khatri_rao(A,A)) @ T.reshape(n^2, k) -- shared by
    every method below except MSPM (which fits B via mcpca._nnls.nnls_batch inside
    fit_tensor; here B is unconstrained, matching every MATLAB
    baseline's B step, none of which impose non-negativity). Uses a plain
    numpy Khatri-Rao (not mcpca._utils.khatri_rao_power, which is numba-jitted
    and requires contiguous input -- A here often isn't, e.g. straight out
    of np.linalg.eig)."""
    n, r = A.shape
    k = T.shape[2]
    A_kr = (A.reshape(n, 1, r) * A.reshape(1, n, r)).reshape(n * n, r)
    Bt = np.linalg.lstsq(A_kr, T.reshape(n * n, k), rcond=None)[0]
    return Bt.T


def run_mspm(T, r, random_state=None):
    """MCPCA (spm_21sym). random_state seeds its random restarts; None draws
    from numpy's global random state."""
    A, B = spm_21sym(T, r, random_state=random_state)
    return A, B


def run_jennrich(T, r, rng):
    """Port of algorithms/jennrich_21.m."""
    n, _, k = T.shape
    z = rng.standard_normal(k)
    zp = rng.standard_normal(k)
    Mz = np.tensordot(T, z, axes=([2], [0]))
    Mzp = np.tensordot(T, zp, axes=([2], [0]))
    eigvals, eigvecs = np.linalg.eig(Mz @ np.linalg.pinv(Mzp))
    order = np.argsort(-np.abs(eigvals))[:r]
    A = np.real(eigvecs[:, order])
    A /= np.linalg.norm(A, axis=0, keepdims=True)
    B = solve_B(A, T)
    return A, B


def _robust_pinv(a):
    """scipy.linalg.pinv's default LAPACK driver (gesdd, divide-and-conquer)
    can still raise "SVD did not converge" on some extreme-condition-number
    matrices (confirmed on real cluster runs at certain p/k/r sweep points,
    even after switching away from numpy's pinv for the same reason).
    Falls back to the slower but more numerically robust gesvd driver,
    which has not been observed to fail on any matrix gesdd failed on."""
    try:
        return scipy_pinv(a)
    except np.linalg.LinAlgError:
        u, s, vh = scipy_svd(a, lapack_driver='gesvd')
        tol = s.max() * max(a.shape) * np.finfo(s.dtype).eps
        s_inv = np.where(s > tol, 1.0 / s, 0.0)
        return (vh.T * s_inv) @ u.T


def run_hogsvd(T, r, pi_val=0.001):
    """Port of the REGULARIZED algorithms/hogsvd.m (Kempf, Goulart & Duncan
    2022, arXiv:2102.09822), not the plain/unregularized version this
    function used to match. Each context's raw M_i is only ever rank
    ~r (not n), so M_i itself is singular -- the fix regularizes each one
    against the pooled sum before inverting: D_i = M_i + pi*sum_j(M_j),
    which is full column rank r (same shared subspace range(A)) even
    though it's still exactly singular in the remaining n-r directions.
    pinv(D_i), not inv(D_i): inv() on a matrix that's only guaranteed
    rank r, not n, fights a condition number of ~1e18-1e19 and returns
    numerical garbage; pinv() correctly restricts to the shared rank-r
    subspace instead. This alone took this benchmark's own sparse-B
    data from ascore~0.25-0.31 (unregularized inv()) to ~1.0000.
    pinv(D_i) is computed once per context (not once per pair) since
    neither depends on the other index in the O(k^2) pair loop.
    """
    n, _, k = T.shape
    M_bar = np.zeros((n, n))
    for i in range(k):
        M_bar += T[:, :, i]
    # scipy's pinv (not numpy's): numpy's SVD-based pinv can raise
    # "SVD did not converge" on these matrices' extreme condition
    # numbers (~1e17-1e18, confirmed directly); scipy's LAPACK-backed
    # SVD handles the same matrices without issue.
    D = [T[:, :, i] + pi_val * M_bar for i in range(k)]
    Dpinv = [_robust_pinv(D[i]) for i in range(k)]

    S = np.zeros((n, n))
    for i in range(k):
        for j in range(i + 1, k):
            S += (D[i] @ Dpinv[j] + D[j] @ Dpinv[i]) / (k * (k - 1))

    # S is generally not symmetric, so eig can return complex-conjugate
    # pairs even though the underlying model is real -- take the real
    # part, same as run_jennrich's own (also non-symmetric) eig() call.
    eigvals, eigvecs = np.linalg.eig(S)
    order = np.argsort(-np.real(eigvals))[:r]
    A = np.real(eigvecs[:, order])

    Ainv = np.linalg.pinv(A)
    # (A^T)^+ == (A^+)^T is an exact Moore-Penrose identity, so
    # Ainv.T gives the identical B for half the cost of a second pinv().
    AinvT = Ainv.T
    B = np.zeros((k, r))
    for i in range(k):
        B[i, :] = np.diag(Ainv @ T[:, :, i] @ AinvT)
    return A, B


def run_jacobi(T, r, max_sweeps=100):
    """Port of comparison_methods/jacobi.m -- Cardoso & Souloumiac's
    classical Jacobi-angle joint diagonalization ("Jacobi angles for
    simultaneous diagonalization", SIAM J. Mat. Anal. Appl. 1995), as
    modified by Kuleshov for low-rank matrices. Distinct from FFDIAG
    (a different, faster simultaneous-diagonalization algorithm already
    ported above as run_ffdiag_ortho/run_ffdiag_nonortho).

    Finds a single n x n orthogonal V that jointly (approximately)
    diagonalizes every T[:, :, i] via repeated pairwise Givens rotations
    (classic Jacobi sweeps), with the MATLAB code's own row/column
    sort-by-diagonal-magnitude heuristic applied after every rotation so
    the most-diagonalized directions end up first. A is then the top-r
    columns of V; B's rows are the diagonal entries of each rotated
    T[:,:,i] in those same r directions.

    Known to be much slower than every other method here -- the paper's
    own text calls this out explicitly ("two orders of magnitude slower
    than the other methods"). That is expected, not a bug: each sweep is
    O(n^2) Givens rotations, each touching all k contexts at once, and
    convergence to the MATLAB code's tight default threshold
    (sqrt(machine eps)) can take many sweeps. max_sweeps caps runtime
    (the original MATLAB loops until convergence with no cap at all).
    """
    n = T.shape[0]
    k = T.shape[2]
    A = T.copy()
    V = np.eye(n)
    threshold = np.sqrt(np.finfo(float).eps)
    outer_sweeps = n - 1  # matches jacobi.m's `k = m-1` with with_sorting=1

    sweeps = 0
    encore = True
    while encore and sweeps < max_sweeps:
        encore = False
        sweeps += 1
        for p in range(outer_sweeps):
            for q in range(p + 1, n):
                row1 = A[p, p, :] - A[q, q, :]
                row2 = A[p, q, :] + A[q, p, :]
                ton = (row1 @ row1) - (row2 @ row2)
                toff = 2.0 * (row1 @ row2)
                if toff == 0 and abs(ton) > threshold:
                    ton, toff = toff, ton
                theta = 0.5 * np.arctan2(toff, ton + np.sqrt(ton * ton + toff * toff))
                c, s = np.cos(theta), np.sin(theta)
                encore = encore or (abs(s) > threshold)
                if abs(s) <= threshold:
                    continue

                Mp = A[:, p, :].copy()
                Mq = A[:, q, :].copy()
                A[:, p, :] = c * Mp + s * Mq
                A[:, q, :] = c * Mq - s * Mp

                rowp = A[p, :, :].copy()
                rowq = A[q, :, :].copy()
                A[p, :, :] = c * rowp + s * rowq
                A[q, :, :] = c * rowq - s * rowp

                temp = V[:, p].copy()
                V[:, p] = c * V[:, p] + s * V[:, q]
                V[:, q] = c * V[:, q] - s * temp

                diagsums = np.abs(np.einsum("iik->i", A))
                if diagsums[q] > diagsums[p]:
                    A[[p, q], :, :] = A[[q, p], :, :]
                    A[:, [p, q], :] = A[:, [q, p], :]
                    V[:, [p, q]] = V[:, [q, p]]

    diagsums = np.abs(np.einsum("iik->i", A))
    order = np.argsort(-diagsums)[:r]
    A_hat = V[:, order]
    B = np.stack([np.diag(A[:, :, i]) for i in range(k)])[:, order]
    return A_hat, B


def run_svd_stacked(X_list, r):
    """"SVD" baseline: top-r left singular vectors of the raw per-context
    SAMPLE data matrices concatenated side by side (p x total_N), i.e. SVD
    of the stacked DATA, not of the covariance tensor T -- distinct from
    run_pca_svd ("PCA/SVD" above), which operates on T reshaped to
    n x (n*k). X_list: list of k arrays, each (p, N_i) for that context's
    samples (mean-centered or not, raw as drawn)."""
    X_stack = np.concatenate(X_list, axis=1)
    U, _, _ = np.linalg.svd(X_stack, full_matrices=False)
    return U[:, :r]


def run_pca_svd(T, r):
    """Port of algorithms/svd_ortho.m -- top-r left singular vectors of
    T reshaped to n x (n*k). Identical to MSPM's own un-refined starting
    point (partial_svd), included so the power-method refinement's own
    contribution is visible against its own initialization."""
    n = T.shape[0]
    U, _, _ = partial_svd(T.reshape(n, -1), r)
    A = U[:, :r]
    B = solve_B(A, T)
    return A, B


def run_pca_stack(T, r):
    """Port of algorithms/pca_u.m -- eigendecompose the across-context
    MEAN covariance (1/k * sum_i T_i), take the top-r eigenvectors by
    eigenvalue magnitude as A. MATLAB's `eig` returns ascending order
    and the .m file slices `end-r+1:end` (the top r); np.linalg.eigh
    does the same ascending order, so the equivalent slice is [:, -r:]
    with columns then reversed to keep the same descending-by-eigenvalue
    convention the other eig-based methods here use."""
    n = T.shape[0]
    mean_cov = T.mean(axis=2)
    eigvals, eigvecs = np.linalg.eigh(mean_cov)
    A = eigvecs[:, -r:][:, ::-1]
    B = solve_B(A, T)
    return A, B


def run_pca_c(T, r, rng, n_clusters_tries=10):
    """PCA-C, per the paper's own description (not file-backed -- no
    .m source exists for this one): run PCA separately on EACH
    context's own covariance (all n eigenvectors, sign-aligned so
    clustering isn't scrambled by the arbitrary +/-1 sign every
    eigensolver returns), pool all n*k eigenvectors together, k-means
    cluster them into r groups, and take each cluster's mean (then
    renormalized) as one shared axis.

    Sign alignment: an eigenvector v and -v are the same axis but would
    land in different, spurious clusters without this -- flip each
    context's eigenvectors so their dot product with the first
    context's corresponding eigenvector is non-negative. (Contexts'
    covariances aren't simultaneously diagonalizable in general, so
    "corresponding" here just means same column index after each
    context's own eigh call, which is an approximation -- reasonable
    since this method is explicitly approximate/heuristic to begin with.)
    """
    from sklearn.cluster import KMeans
    n = T.shape[0]
    k = T.shape[2]
    all_vecs = []
    ref = None
    for i in range(k):
        _, eigvecs = np.linalg.eigh(T[:, :, i])
        if ref is None:
            ref = eigvecs
        else:
            flip = np.sign(np.sum(eigvecs * ref, axis=0))
            flip[flip == 0] = 1.0
            eigvecs = eigvecs * flip
        all_vecs.append(eigvecs)
    pooled = np.concatenate(all_vecs, axis=1).T  # (n*k, n)

    km = KMeans(n_clusters=r, n_init=n_clusters_tries,
                random_state=rng.integers(2**32 - 1))
    labels = km.fit_predict(pooled)
    A = km.cluster_centers_.T  # (n, r)
    norms = np.linalg.norm(A, axis=0, keepdims=True)
    norms[norms == 0] = 1.0  # an empty/degenerate cluster -> leave its (zero) column as-is
    A = A / norms
    B = solve_B(A, T)
    return A, B


def ffdiag_update(R_tau, ortho):
    """Port of algorithms/ffdiag_update.m. R_tau: list of symmetric
    matrices. Single FFDIAG update step; ortho=True for the orthogonal
    variant's skew-symmetric W, False for the general (non-orthogonal)
    variant's closed-form 2x2 solve."""
    n_lags = len(R_tau)
    dim = R_tau[0].shape[0]
    Dk = [np.diag(np.diag(R)) for R in R_tau]
    Ek = [R_tau[t] - Dk[t] for t in range(n_lags)]
    W = np.zeros((dim, dim))

    if not ortho:
        z = np.zeros((dim, dim))
        y = np.zeros((dim, dim))
        for i in range(dim):
            for j in range(dim):
                for tau in range(n_lags):
                    z[i, j] += Dk[tau][i, i] * Dk[tau][j, j]
                    y[i, j] += Dk[tau][j, j] * Ek[tau][i, j]
        for i in range(dim):
            for j in range(i + 1, dim):
                denom = z[j, j] * z[i, i] - z[i, j] * z[i, j]
                W[i, j] = (z[i, j] * y[j, i] - z[i, i] * y[i, j]) / denom
                W[j, i] = (z[i, j] * y[i, j] - z[j, j] * y[j, i]) / denom
    else:
        num = np.zeros((dim, dim))
        den = np.zeros((dim, dim))
        for i in range(dim):
            for j in range(i + 1, dim):
                for tau in range(n_lags):
                    num[i, j] += Ek[tau][i, j] * (Dk[tau][i, i] - Dk[tau][j, j])
                    den[i, j] += (Dk[tau][i, i] - Dk[tau][j, j]) ** 2
                W[i, j] = num[i, j] / den[i, j]
                W[j, i] = -W[i, j]
    return W


def run_ffdiag_ortho(T, r, eps=1e-8, max_iter=100):
    """Port of algorithms/ffdiag_ortho.m -- BSS via FFDIAG, constrained to
    an orthogonal mixing matrix (updates V by expm(W) with W forced
    skew-symmetric each step).

    Returns the FULL (dim x dim) diagonalizer, NOT truncated to r --
    confirmed directly against the paper's own validation script
    (compare_21_nonorthogonal_fix_size.m calls `ffdiag_nonortho(T)` with
    no r argument at all and scores the untruncated output). The earlier
    version of this docstring claimed truncating to the first r columns
    "matches how the MATLAB driver uses it" -- that was never verified
    and turned out to be false: truncating before scoring discards
    whichever of the p recovered components the greedy matcher
    (reorder_columns.m / similarity_measures) would have
    picked as the best r, since FFDIAG's output has no natural
    importance ordering the way PCA/SVD's does. On a p=100,k=50,r=60
    test case this single truncation bug was the entire difference
    between ascore=0.58 (truncated) and ascore=1.0 (untruncated,
    correctly scored) -- not a real accuracy gap in the algorithm."""
    from scipy.linalg import expm
    dim = T.shape[0]
    k = T.shape[2]
    R_tau_old = [T[:, :, i] for i in range(k)]
    W = np.zeros((dim, dim))
    V = np.eye(dim)
    C = list(R_tau_old)
    n_iter = 0
    theta = 0.9
    iter_eps = 1.0
    I = np.eye(dim)
    off_mask = ~np.eye(dim, dtype=bool)

    while iter_eps > eps and n_iter < max_iter:
        n_iter += 1
        Vn1 = V.copy()
        IW = I + W
        C = [IW @ c @ IW.T for c in C]
        W = ffdiag_update(C, True)
        fro = np.linalg.norm(W, 'fro')
        if fro > theta:
            W = W * theta / fro
        V = expm(W) @ V
        delta = np.sum((V - Vn1)[off_mask] ** 2)
        iter_eps = delta / (dim * (dim - 1))

    invV = np.linalg.inv(V)
    A_full = invV / np.linalg.norm(invV, axis=0, keepdims=True)
    B_full = np.zeros((k, dim))
    for i in range(k):
        B_full[i, :] = np.diag(A_full.T @ R_tau_old[i] @ A_full)
    return A_full, B_full


def run_ffdiag_nonortho(T, r, eps=1e-10, max_iter=100):
    """Port of algorithms/ffdiag_nonortho.m -- same as run_ffdiag_ortho but
    V updates as (I+W)@V directly (no expm, no skew-symmetry constraint
    on W), allowing a non-orthogonal mixing matrix.

    MATLAB order (confirmed against the actual .m source): W is
    recomputed via ffdiag_update FIRST, and that NEW W is what updates V
    (`V = (eye(dim)+W)*V`, using the W just computed, not the one from
    before this iteration). An earlier version of this port computed
    `IW = I + W` before updating W and reused that stale IW for both the
    C transform and the V update -- V then never moved at all (W=0 on
    iteration 1 -> IW=I -> V stays I -> the convergence check sees zero
    change and exits after a single iteration, regardless of the data).
    That's why ascore came out flat/insensitive to k.

    Running the MATLAB-correct update order for real exposes a genuine
    instability in the algorithm, not an artifact of the fix: repeated
    non-orthogonal (unconstrained, merely norm-clipped) congruence
    transforms can drive the diagonal entries of two lags together,
    making ffdiag_update's 2x2 closed-form solve divide by (near) zero.
    MATLAB's inv()/pinv() just warn and return Inf/NaN in that case
    rather than raising; numpy's SVD-based inv/pinv raises LinAlgError
    on the resulting singular/NaN matrix. Catch that and fall back to a
    random guess (matching what an Inf/NaN mixing matrix means in
    practice: this trial failed) instead of crashing the whole sweep.
    """
    dim = T.shape[0]
    k = T.shape[2]
    R_tau_old = [T[:, :, i] for i in range(k)]
    W = np.zeros((dim, dim))
    V = np.eye(dim)
    C = list(R_tau_old)
    niter = 0
    theta = 0.9
    iter_eps = 1.0
    I = np.eye(dim)
    off_mask = ~np.eye(dim, dtype=bool)

    with np.errstate(divide='ignore', invalid='ignore'):
        while iter_eps > eps and niter < max_iter:
            niter += 1
            Vn1 = V.copy()
            IW_old = I + W
            C = [IW_old @ c @ IW_old.T for c in C]
            W = ffdiag_update(C, False)
            fro = np.linalg.norm(W, 'fro')
            if fro > theta:
                W = W * theta / fro
            if not np.all(np.isfinite(W)):
                break
            V = (I + W) @ V
            delta = np.sum((V - Vn1)[off_mask] ** 2)
            iter_eps = delta / (dim * (dim - 1))

    try:
        if not np.all(np.isfinite(V)):
            raise np.linalg.LinAlgError("non-finite V")
        invV = np.linalg.inv(V)
        A_full = invV / np.linalg.norm(invV, axis=0, keepdims=True)
        Apinv = np.linalg.pinv(A_full)
        B_full = np.zeros((k, dim))
        for i in range(k):
            B_full[i, :] = np.diag(Apinv @ R_tau_old[i] @ Apinv.T)
    except np.linalg.LinAlgError:
        # matches MATLAB's silent Inf/NaN-on-singular behavior in effect:
        # this trial failed to converge to a usable mixing matrix, so
        # score it as a failure (near-chance) rather than crashing.
        A_full = np.random.randn(dim, dim)
        A_full /= np.linalg.norm(A_full, axis=0, keepdims=True)
        B_full = np.zeros((k, dim))
    # NOT truncated to [:, :r] -- see run_ffdiag_ortho's docstring: the
    # untruncated (dim x dim) output must be scored directly against the
    # r-column ground truth (similarity_measures already supports A_hat having
    # more columns than A_true), matching the paper's own validation
    # script exactly. Truncating here was the actual cause of this
    # method's apparent poor accuracy, not a real algorithmic limitation.
    return A_full, B_full


try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        if args and callable(args[0]) and len(args) == 1 and not kwargs:
            return args[0]
        return lambda f: f


@njit(cache=True)
def _qrj1d_sweep(X, L, U, n, m, N):
    """One full QRJ1D sweep (Givens-rotation phase + LU-elimination
    phase), jitted. Mutates X, L, U in place. The 2x2 eigenvector needed
    per Givens pair is computed in closed form (symmetric 2x2 eigenvalue
    formula) instead of calling np.linalg.svd on a 2x2 matrix -- same
    answer, but avoids ~n(n-1)/2 per-sweep LAPACK dispatch calls, each
    wildly oversized for a 2x2 problem.
    """
    # --- Givens-rotation phase ---
    for i in range(1, n):
        for j in range(i):
            g00 = 0.0
            g01 = 0.0
            g11 = 0.0
            for t in range(N):
                r0 = -X[i, i + t * n] + X[j, j + t * n]
                r1 = -2.0 * X[i, j + t * n]
                g00 += r0 * r0
                g01 += r0 * r1
                g11 += r1 * r1

            tr = g00 + g11
            diff = g00 - g11
            disc = np.sqrt((diff * diff) / 4.0 + g01 * g01)
            lam_max = tr / 2.0 + disc
            if g01 != 0.0:
                v0 = g01
                v1 = lam_max - g00
            else:
                if g00 >= g11:
                    v0, v1 = 1.0, 0.0
                else:
                    v0, v1 = 0.0, 1.0
            nv = np.sqrt(v0 * v0 + v1 * v1)
            v0 /= nv
            v1 /= nv
            theta = 0.5 * np.arctan(v1 / v0)
            c = np.cos(theta)
            s = np.sin(theta)

            for t in range(N):
                ci = i + t * n
                cj = j + t * n
                for row in range(n):
                    xj = X[row, cj]
                    xi = X[row, ci]
                    X[row, cj] = c * xj - s * xi
                    X[row, ci] = c * xi + s * xj

            for col in range(m):
                xj = X[j, col]
                xi = X[i, col]
                X[j, col] = c * xj - s * xi
                X[i, col] = s * xj + c * xi

            for col in range(n):
                uj = U[j, col]
                ui = U[i, col]
                U[j, col] = c * uj - s * ui
                U[i, col] = s * uj + c * ui

    # --- LU elimination phase ---
    for i in range(n):
        for j in range(i + 1, n):
            num = 0.0
            den = 0.0
            for col in range(m):
                if (col - j) % n != 0:
                    num += X[i, col] * X[j, col]
                    den += X[i, col] * X[i, col]
            a = -num / den
            if a > 1.0:
                a = 1.0
            elif a < -1.0:
                a = -1.0

            for col in range(m):
                X[j, col] = a * X[i, col] + X[j, col]
            for t in range(N):
                ci = i + t * n
                cj = j + t * n
                for row in range(n):
                    X[row, cj] = a * X[row, ci] + X[row, cj]
            for col in range(n):
                L[j, col] = L[j, col] + a * L[i, col]


def run_qrj1d(T, r, err_tol=1e-4, max_iter=200, rbalance=3):
    """Port of algorithms/qrj1d.m (Afsari's LU/QR-based non-orthogonal
    joint diagonalizer), default 'B' mode (stop when max(abs(LU-I))
    drops below err_tol*n). Each sweep: a Givens-rotation phase (builds
    U, jointly acting on all N=k blocks at once) followed by an LU
    elimination phase (builds L), then B <- L@U@B; periodic row-balancing
    every `rbalance` sweeps. Returns the FULL (square, dim=p)
    diagonalizer, NOT truncated to r -- same fix as run_ffdiag_ortho/
    run_ffdiag_nonortho and for the same reason: confirmed directly
    against real MATLAB qrj1d.m that truncating to the first r columns
    before scoring is wrong (0.82 truncated vs 1.0 untruncated on a
    p=100,k=50,r=60 test case). QRJ1D's output has no natural
    importance ordering the way an eigenvalue-sorted method's does, so
    the greedy matcher (similarity_measures) must search all p columns for
    the best r, not just whichever r happen to come first.

    The per-sweep double loop (_qrj1d_sweep) is numba-jitted: a pure
    Python version of this same loop took ~3.75s/sweep at n=100 (dense
    with ~n^2/2 tiny per-pair operations, each previously dispatching a
    full np.linalg.svd call on a 2x2 matrix); jitting plus a closed-form
    2x2 eigenvector formula removes both the SVD-call overhead and the
    Python-loop overhead.
    """
    n = T.shape[0]
    N = T.shape[2]
    m = n * N
    X = np.hstack([T[:, :, t] for t in range(N)])  # (n, n*N), MATLAB reshape(T,n,n*N)
    B = np.eye(n)
    I_n = np.eye(n)

    ERR = err_tol * n
    err = err_tol * n + 1
    k_iter = 0
    while err > ERR and k_iter < max_iter:
        k_iter += 1
        L = np.eye(n)
        U = np.eye(n)

        _qrj1d_sweep(X, L, U, n, m, N)

        B = L @ U @ B
        err = np.max(np.abs(L @ U - I_n))

        if k_iter % rbalance == 0:
            d = np.sum(np.abs(X), axis=1)
            D = np.diag(N / d)
            for t in range(N):
                X[:, t * n:(t + 1) * n] = D @ X[:, t * n:(t + 1) * n] @ D
            B = D @ B

    Y = X
    Binv = np.linalg.inv(B)
    scalars = np.linalg.norm(Binv, axis=0, keepdims=True)
    A_full = Binv / scalars
    B_factor_full = np.zeros((N, n))
    for i in range(N):
        Dmatrix = Y[:, i * n:(i + 1) * n]
        B_factor_full[i, :] = np.diag(Dmatrix)
    B_factor_full = B_factor_full * (scalars ** 2)

    return A_full, B_factor_full


def run_als(T, r, rng, n_iter_max=50):
    """tensorly CP-ALS on the raw (unconstrained) 3-way tensor, factors 1
    and 2 averaged into one A afterward. See module docstring: weaker
    than the paper's true constrained-symmetric ALS. n_iter_max=50, not
    tensorly's own default of 100+ or an until-converged run: measured
    directly, ascore plateaus by ~30-50 iterations on this problem
    (0.78 at 30, 0.80 at 50, 0.84 at 100) while cost keeps climbing
    roughly linearly (17s at 30 -> 37s at 100 per call, n=100,r=80) --
    letting it run longer buys little accuracy for a lot of wall-clock."""
    from tensorly.decomposition import parafac  # local import: only run_als needs tensorly,
    # and cluster_fig2b's sweep never calls it (real MATLAB tensorlab_als replaces it there) --
    # a module-level import would make tensorly a hard dependency for everyone else too.
    cp = parafac(T, rank=r, n_iter_max=n_iter_max, init="random",
                  random_state=int(rng.integers(0, 2**31 - 1)))
    A1, A2, _ = cp.factors
    A = (A1 + A2) / 2
    A /= np.linalg.norm(A, axis=0, keepdims=True)
    B = solve_B(A, T)
    return A, B


def _mode_update(T_mat0, Aother, Bcur, n, k, r):
    """One CP-ALS mode-0 linear update: solve for A1 (n x r) minimizing
    sum_{i,j,l} (T[i,j,l] - sum_p A1[i,p]*Aother[j,p]*Bcur[l,p])^2,
    holding Aother (the "mode-1" copy) and Bcur (mode-2) fixed. This is
    the standard (linear, unconstrained-per-mode) CP-ALS update rule --
    the Khatri-Rao design matrix D has row index j*k+l matching
    T_mat0 = T.reshape(n, n*k)'s own column ordering exactly."""
    D = (Aother.reshape(n, 1, r) * Bcur.reshape(1, k, r)).reshape(n * k, r)
    A1T, *_ = np.linalg.lstsq(D, T_mat0.T, rcond=None)
    return A1T.T


def run_als_symmetric(T, r, rng, n_iter_max=50, gauss_seidel_refine=True):
    """True constrained/symmetric ALS for T_i = A diag(B_i) A^T -- ties
    the two copies of A together at EVERY iteration, unlike run_als
    (which runs a standard, fully-independent unconstrained CP-ALS to
    convergence and only averages its two drifted-apart copies once at
    the very end). This matches the INDSCAL-style algorithm Tensorlab's
    tensorlab_als.m actually runs via its tied-variable SDF model.

    Each outer iteration: (1) solve for B given the current shared A
    (standard linear LS, same solve_B everyone else here uses); (2)
    solve for a new A via the mode-0 CP-ALS update, holding B and the
    *current* A (playing mode-1's role) fixed -- one linear solve; (3)
    if gauss_seidel_refine, immediately do a second mode-0 update using
    the just-computed A as the new frozen mode-1 stand-in (a
    Gauss-Seidel inner refinement -- since T's slices are exactly
    symmetric, a "mode-1 update" is mathematically the identical linear
    problem as a "mode-0 update" with the fixed/frozen copy swapped in,
    so this reduces to re-solving step (2) with the fresher stand-in,
    not a separate derivation).
    """
    n, _, k = T.shape
    T_mat0 = T.reshape(n, n * k)
    A = rng.standard_normal((n, r))
    A /= np.linalg.norm(A, axis=0, keepdims=True)

    for _ in range(n_iter_max):
        B = solve_B(A, T)
        A_new = _mode_update(T_mat0, A, B, n, k, r)
        if gauss_seidel_refine:
            A_new = _mode_update(T_mat0, A_new, B, n, k, r)
        A = A_new / np.linalg.norm(A_new, axis=0, keepdims=True)

    B = solve_B(A, T)
    return A, B


def run_nls(T, r, rng, max_iter=200):
    """Minimize ||T_hat - T||^2 via L-BFGS-B with an analytic gradient,
    seeded from the SVD baseline. A literal scipy.optimize.least_squares
    Levenberg-Marquardt call (a dense (n^2*k) x (n*r+k*r) Jacobian) is
    intractable at paper scale (n=100,r=80: ~5e5 residuals x ~1.2e4
    params) -- forming and factoring that dense matrix is what
    Tensorlab's ccpd_nls avoids internally via a structured Gauss-Newton
    step; this uses the same trick at a cruder level, an O(n^2 k r)
    analytic gradient (same cost as one residual evaluation) instead of
    ever forming the Jacobian. Not a port of Tensorlab's solver, but the
    same objective, solved by a comparably matrix-free method."""
    n, _, k = T.shape
    A0, B0 = run_pca_svd(T, r)

    def loss_and_grad(x):
        A = x[:n * r].reshape(n, r)
        B = x[n * r:].reshape(k, r)
        T_hat = np.einsum("ip,kp,jp->ijk", A, B, A)
        R = T_hat - T
        loss = float(np.sum(R * R))
        gA = 2 * (np.einsum("ajk,jp,kp->ap", R, A, B)
                  + np.einsum("iak,ip,kp->ap", R, A, B))
        gB = 2 * np.einsum("ijb,ip,jp->bp", R, A, A)
        return loss, np.concatenate([gA.ravel(), gB.ravel()])

    x0 = np.concatenate([A0.ravel(), B0.ravel()])
    sol = minimize(loss_and_grad, x0, jac=True, method="L-BFGS-B",
                    options=dict(maxiter=max_iter))
    A = sol.x[:n * r].reshape(n, r)
    B = sol.x[n * r:].reshape(k, r)
    A /= np.linalg.norm(A, axis=0, keepdims=True)
    return A, B


METHODS = ["MSPM", "Jennrich", "PCA/SVD", "ALS", "NLS"]


def _run_method(name, T, r, rng):
    t0 = time.perf_counter()
    if name == "MSPM":
        A, B = run_mspm(T, r)
    elif name == "Jennrich":
        A, B = run_jennrich(T, r, rng)
    elif name == "PCA/SVD":
        A, B = run_pca_svd(T, r)
    elif name == "ALS":
        A, B = run_als(T, r, rng)
    elif name == "NLS":
        A, B = run_nls(T, r, rng)
    else:
        raise ValueError(name)
    return A, B, time.perf_counter() - t0


def log_recon_error(T, A_hat, B_hat):
    T_hat = np.einsum("np,kp,mp->nmk", A_hat, B_hat, A_hat)
    return float(np.log10(np.linalg.norm(T - T_hat) / np.linalg.norm(T)))


# ----------------------------------------------------------------------
# test_21_orthogonal.m / test_21_nonorthogonal.m replication
# ----------------------------------------------------------------------

def run_21_comparison(orthogonal, out_path, n=100, k=50, noise_rel=1/100,
                       n_trials=40, seed=1, verbose=True):
    """n, k, r=n-20, noise=1/100 all match the MATLAB script exactly;
    n_trials=40 matches test_21_orthogonal.m's 40 repeats at fixed size
    (dim_vals = repmat(100,1,40) is NOT a size sweep -- every trial uses
    the same n=100, only the random draw changes). Writes incrementally
    to out_path and skips trials already present, so an interrupted run
    (ALS/NLS make each trial ~1-2 min at this size) can be resumed."""
    import csv
    r = n - 20
    regime = "orthogonal" if orthogonal else "nonorthogonal"
    fieldnames = ["regime", "method", "trial", "time", "ascore", "log_recon_error"]

    done_trials = set()
    if out_path.exists():
        with open(out_path, newline="") as f:
            for row in csv.DictReader(f):
                done_trials.add(int(row["trial"]))

    write_header = not out_path.exists()
    f = open(out_path, "a", newline="")
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    if write_header:
        writer.writeheader()

    rng = np.random.default_rng(seed)
    for trial in range(n_trials):
        A_true, B_true, lam_true, T_true = generate_ground_truth(n, k, r, orthogonal, rng)
        if trial in done_trials:
            continue
        T = add_noise(T_true, noise_rel, rng)
        for name in METHODS:
            A_hat, B_hat, elapsed = _run_method(name, T, r, rng)
            row = {
                "regime": regime, "method": name, "trial": trial, "time": elapsed,
                "ascore": similarity_measures(A_true, A_hat)[0],
                "log_recon_error": log_recon_error(T_true, A_hat, B_hat),
            }
            writer.writerow(row)
            f.flush()
        if verbose:
            print(f"  [{regime}] trial {trial+1}/{n_trials} done", flush=True)
    f.close()
    return pd.read_csv(out_path)


# ----------------------------------------------------------------------
# One-dimension-at-a-time sweeps (p, k, or r varying, the other two held
# fixed) -- isolates which dimension actually drives each method's
# accuracy/speed gap from MSPM, rather than the single fixed-size (n=100,
# k=50, r=80) comparison above. Same nonorthogonal ground truth (the
# regime where MSPM's advantage over every baseline was real, not just a
# speed edge) and noise=1/100. Baseline p=100, k=50, r=30 -- r kept
# smaller than the fixed-size comparison's r=80 so NLS/ALS stay
# affordable across a range of p and k values too.
# ----------------------------------------------------------------------

SWEEP_BASELINE = dict(p=100, k=50, r=30)
SWEEPS = {
    # Original 4-5 points/sweep read as too thin; densified while keeping
    # every original value (so a rerun's incremental-save/resume skips
    # them and only computes the new intermediate points).
    "p": dict(values=(50, 60, 75, 100, 125, 150, 175, 200), fixed=dict(k=50, r=30)),
    "k": dict(values=(20, 35, 50, 75, 100, 150, 200), fixed=dict(p=100, r=30)),
    "r": dict(values=(10, 15, 20, 25, 30, 40, 50, 60), fixed=dict(p=100, k=50)),
}


def run_param_sweep(sweep, out_path, values=None, n_trials=5,
                     noise_rel=1/100, seed=1, verbose=True):
    """Vary one of {p, k, r} (SWEEPS[sweep]) holding the other two at
    SWEEP_BASELINE, nonorthogonal ground truth. Same incremental-save/
    resume behavior as run_21_comparison."""
    import csv
    cfg = SWEEPS[sweep]
    if values is None:
        values = cfg["values"]
    fixed = cfg["fixed"]
    fieldnames = ["sweep", "value", "method", "trial", "time", "ascore", "log_recon_error"]

    done = set()
    if out_path.exists():
        with open(out_path, newline="") as f:
            for row in csv.DictReader(f):
                done.add((int(row["value"]), int(row["trial"])))

    write_header = not out_path.exists()
    f = open(out_path, "a", newline="")
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    if write_header:
        writer.writeheader()

    rng = np.random.default_rng(seed)
    for val in values:
        dims = {**SWEEP_BASELINE, **fixed, sweep: val}
        for trial in range(n_trials):
            A_true, B_true, lam_true, T_true = generate_ground_truth(
                dims["p"], dims["k"], dims["r"], orthogonal=False, rng=rng)
            if (val, trial) in done:
                continue
            T = add_noise(T_true, noise_rel, rng)
            for name in METHODS:
                A_hat, B_hat, elapsed = _run_method(name, T, dims["r"], rng)
                row = {
                    "sweep": sweep, "value": val, "method": name, "trial": trial,
                    "time": elapsed, "ascore": similarity_measures(A_true, A_hat)[0],
                    "log_recon_error": log_recon_error(T_true, A_hat, B_hat),
                }
                writer.writerow(row)
                f.flush()
            if verbose:
                print(f"  [{sweep}={val}] trial {trial+1}/{n_trials} done", flush=True)
    f.close()
    return pd.read_csv(out_path)


# ----------------------------------------------------------------------
# Figure-2B-style sweeps: sparse non-negative B + finite-sample noise,
# matching this repo's own applications / the MCPCA preprint's SI 4.3
# setup (rather than the direct-noise, unit-norm-B setting SWEEPS above
# uses). This matters because it changes MSPM's own runtime-vs-p
# behavior: under SWEEPS (low direct noise, r held fixed while p grows),
# growing p pushes r random directions in a bigger ambient space toward
# mutual orthogonality by concentration of measure, so the power method
# needs *fewer* iterations as p grows -- almost exactly canceling the
# per-iteration cost's real growth with p, and MSPM's time comes out
# roughly flat. Real finite-sample noise doesn't shrink with p the same
# way, so iteration count stays roughly constant instead of dropping,
# and MSPM's time grows with p as the per-iteration cost alone would
# predict (verified directly: mean_niter ~13-16 and dropping under
# SWEEPS's regime vs ~19-21 and flat here, at matched p range).
#
# All five methods run here. ALS is capped at n_iter_max=20 (well short
# of full convergence, kept affordable up to p=400/k=800; measured to
# plateau fast in iteration count, so this cap mostly just slows it,
# not starves it). NLS was capped the same way originally, but that was
# a mistake: verified directly (p=100,k=50,r=60) that NLS is still
# improving sharply at 20 iterations (ascore 0.48) and needs ~250 to
# fully converge -- a 20-iteration cap was starving a genuinely strong
# method, not giving it a fair fight. Raised to max_iter=200: reaches
# ascore~0.999 (matching MSPM) in every config tested (p=100 and
# p=400), while a literal maxiter=500 was rejected -- scipy's L-BFGS-B
# keeps grinding toward its strict internal ftol/gtol long after the
# practical accuracy has plateaued, especially at large p (one p=400
# call ran 13+ minutes at maxiter=500 for no further ascore gain over
# what maxiter=50 already reached there). NLS is still the wall-clock
# bottleneck at this scale even at 200.
# ----------------------------------------------------------------------

FIG2B_METHODS = ["MSPM", "ALS", "Jennrich", "PCA/SVD", "NLS"]
FIG2B_SWEEPS = {
    # Widened toward a 10-400 span and densified; two constraints keep it
    # from being literally 10-400 on every sweep: p can't go below the
    # fixed r=60 (r must be <= p), and r can't exceed the fixed p=100
    # (same constraint from the other side) without also changing that
    # sweep's fixed dimension, which would break comparability with the
    # already-published points at the old baseline.
    "p": dict(values=(60, 80, 100, 125, 150, 200, 250, 300, 350, 400), fixed=dict(k=50, r=60)),
    "k": dict(values=(10, 20, 35, 50, 75, 100, 150, 200, 300, 400, 800), fixed=dict(p=100, r=60)),
    "r": dict(values=(10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100), fixed=dict(p=100, k=50)),
}


def generate_ground_truth_fig2b(p, k, r, rng, b_density=0.5):
    """A: incoherent (raw unit-norm Gaussian columns). B: sparse
    non-negative, |N(0,1)| nonzero entries at the given density.

    SI 4.3's own setup uses density=0.2, but that's only safe when k is
    large enough: each component's nonzero-entry count is ~Binomial(k,
    density), so P(a component is all-zero across every context) =
    (1-density)^k -- at density=0.2, k=10 (the bottom of the k sweep)
    that's ~10.7%, i.e. ~6 of 60 components effectively absent from the
    data on every single draw (verified directly: 30 independent draws
    at p=100,k=10,r=60 had 1-10 all-zero components each, never zero).
    That's a genuine data-coverage failure, not a convergence issue, and
    it isn't specific to k -- it only stayed invisible at k>=50 because
    (1-density)^k is negligible there regardless of density. Raised to
    0.5 so it's negligible even at k=10 (expected missing: 0.06/60)."""
    A = rng.standard_normal((p, r))
    A /= np.linalg.norm(A, axis=0, keepdims=True)
    mask = rng.random((k, r)) < b_density
    B = mask * np.abs(rng.standard_normal((k, r)))
    T = np.einsum("np,kp,mp->nmk", A, B, A)
    return A, B, T


def generate_ground_truth_fig2b_v2(p, k, r, rng, eps=0.01, orthogonal=False):
    """Corrected version of generate_ground_truth_fig2b: density is set
    per-(k,r) via generate_distinct_B.required_density (max(0.2, the smallest
    density keeping E[# all-zero columns] < eps) -- 0.2 matches the
    paper's own compare_gaussian_nonorthogonal.m exactly, and is already
    safe everywhere in this sweep except k<=35; the blanket 0.5 the
    original generate_ground_truth_fig2b uses was never actually needed
    outside that narrow range), AND B is drawn via rejection sampling
    (generate_distinct_B.draw_distinct_B) to additionally guarantee no column is
    all-zero and no two columns are pairwise collinear -- a correctness
    requirement the density choice alone does not guarantee (see
    generate_distinct_B.py's docstring: a pair of singleton-support columns
    landing on the same context are trivially collinear regardless of
    density).

    orthogonal=True additionally QR-orthogonalizes A's columns into an
    orthonormal r-frame (same transform as the old generate_ground_truth's
    orthogonal=True path / the MATLAB test_21_orthogonal.m script) --
    for the Supplementary-Figure-S2 orthogonal-A counterpart of this
    (non-orthogonal) Figure 2B/2C generator. B's generation is otherwise
    identical in both cases -- confirmed against the actual GitHub source
    (test_21_orthogonal.m) that orthogonality only ever applies to A,
    never to B."""
    from generate_distinct_B import draw_distinct_B
    A = rng.standard_normal((p, r))
    A /= np.linalg.norm(A, axis=0, keepdims=True)
    if orthogonal:
        Q, _ = np.linalg.qr(A)
        A = Q[:, :r]
    B, n_tries, density_used = draw_distinct_B(k, r, rng, eps=eps)
    T = np.einsum("np,kp,mp->nmk", A, B, A)
    return A, B, T, density_used, n_tries


def add_noise_finite_sample(T, N, rng):
    """Replace each exact T_i with the empirical covariance of N samples
    drawn from N(0, T_i) -- real finite-sample estimation noise, not an
    injected perturbation of a fixed relative size."""
    n, _, k = T.shape
    T_noisy = np.empty_like(T)
    for i in range(k):
        eigval, eigvec = np.linalg.eigh(T[:, :, i])
        eigval = np.clip(eigval, 0, None)
        sqrt_Ti = eigvec @ np.diag(np.sqrt(eigval)) @ eigvec.T
        X = rng.standard_normal((N, n)) @ sqrt_Ti.T
        T_noisy[:, :, i] = np.cov(X, rowvar=False)
    return T_noisy


def draw_finite_sample_data(T, N, rng):
    """Same draw as add_noise_finite_sample, but also returns the raw
    per-context sample matrices (list of k arrays, each N x n) needed by
    run_svd_stacked -- that method works on the stacked SAMPLE data
    itself, not on the empirical covariance tensor every other method
    uses, so it needs the samples kept around rather than discarded."""
    n, _, k = T.shape
    T_noisy = np.empty_like(T)
    X_list = []
    for i in range(k):
        eigval, eigvec = np.linalg.eigh(T[:, :, i])
        eigval = np.clip(eigval, 0, None)
        sqrt_Ti = eigvec @ np.diag(np.sqrt(eigval)) @ eigvec.T
        X = rng.standard_normal((N, n)) @ sqrt_Ti.T
        T_noisy[:, :, i] = np.cov(X, rowvar=False)
        X_list.append(X.T)  # (n, N), matching run_svd_stacked's expected shape
    return T_noisy, X_list


def run_fig2b_sweep(sweep, out_path, values=None, n_trials=5, n_samples=1000,
                     als_n_iter_max=20, nls_max_iter=200, seed=1, verbose=True):
    import csv
    cfg = FIG2B_SWEEPS[sweep]
    if values is None:
        values = cfg["values"]
    fixed = cfg["fixed"]
    baseline = dict(p=100, k=50, r=60)
    fieldnames = ["sweep", "value", "method", "trial", "time", "ascore", "log_recon_error"]

    done = set()
    if out_path.exists():
        with open(out_path, newline="") as f:
            for row in csv.DictReader(f):
                done.add((row["method"], int(row["value"]), int(row["trial"])))

    write_header = not out_path.exists()
    f = open(out_path, "a", newline="")
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    if write_header:
        writer.writeheader()

    rng = np.random.default_rng(seed)
    for val in values:
        dims = {**baseline, **fixed, sweep: val}
        for trial in range(n_trials):
            A_true, B_true, T_exact = generate_ground_truth_fig2b(
                dims["p"], dims["k"], dims["r"], rng)
            T = add_noise_finite_sample(T_exact, n_samples, rng)
            for name in FIG2B_METHODS:
                if (name, val, trial) in done:
                    continue
                t0 = time.perf_counter()
                if name == "MSPM":
                    A_hat, B_hat = run_mspm(T, dims["r"])
                elif name == "ALS":
                    A_hat, B_hat = run_als(T, dims["r"], rng, n_iter_max=als_n_iter_max)
                elif name == "Jennrich":
                    A_hat, B_hat = run_jennrich(T, dims["r"], rng)
                elif name == "PCA/SVD":
                    A_hat, B_hat = run_pca_svd(T, dims["r"])
                elif name == "NLS":
                    A_hat, B_hat = run_nls(T, dims["r"], rng, max_iter=nls_max_iter)
                else:
                    raise ValueError(name)
                elapsed = time.perf_counter() - t0
                row = {
                    "sweep": sweep, "value": val, "method": name, "trial": trial,
                    "time": elapsed, "ascore": similarity_measures(A_true, A_hat)[0],
                    "log_recon_error": log_recon_error(T_exact, A_hat, B_hat),
                }
                writer.writerow(row)
                f.flush()
            if verbose:
                print(f"  [fig2b {sweep}={val}] trial {trial+1}/{n_trials} done", flush=True)
    f.close()
    return pd.read_csv(out_path)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["fixed_size", "sweep", "fig2b_sweep"], default="fixed_size")
    p.add_argument("--sweep_trials", type=int, default=5)
    # The MATLAB scripts use 40 trials; at n=100 ALS+NLS make each trial
    # roughly a minute here (no Tensorlab-equivalent fast solver in
    # Python -- see module docstring), so 40 trials/regime is ~80
    # minutes. Default is lower and resumable (rerun to add more trials).
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--k", type=int, default=50)
    args = p.parse_args()
    out_dir = Path(__file__).parent

    if args.mode == "fixed_size":
        print(f"Running orthogonal (n={args.n}, k={args.k}, trials={args.trials})...")
        df_o = run_21_comparison(True, out_dir / "algorithm_comparison_orthogonal.csv",
                                  n=args.n, k=args.k, n_trials=args.trials)

        print(f"Running nonorthogonal (n={args.n}, k={args.k}, trials={args.trials})...")
        df_n = run_21_comparison(False, out_dir / "algorithm_comparison_nonorthogonal.csv",
                                  n=args.n, k=args.k, n_trials=args.trials)

        df = pd.concat([df_o, df_n], ignore_index=True)
        summary = df.groupby(["regime", "method"])[["ascore", "log_recon_error", "time"]].agg(["mean", "std"])
        print(summary)
    elif args.mode == "sweep":
        for sweep in SWEEPS:
            print(f"Running sweep={sweep} (baseline {SWEEP_BASELINE}, "
                  f"fixed={SWEEPS[sweep]['fixed']}, values={SWEEPS[sweep]['values']}, "
                  f"trials={args.sweep_trials})...")
            df = run_param_sweep(sweep, out_dir / f"algorithm_sweep_{sweep}.csv",
                                  n_trials=args.sweep_trials)
            summary = df.groupby(["value", "method"])[["ascore", "log_recon_error", "time"]].agg(["mean", "std"])
            print(summary)
    else:
        for sweep in FIG2B_SWEEPS:
            print(f"Running fig2b sweep={sweep} (fixed={FIG2B_SWEEPS[sweep]['fixed']}, "
                  f"values={FIG2B_SWEEPS[sweep]['values']}, trials={args.sweep_trials})...")
            df = run_fig2b_sweep(sweep, out_dir / f"algorithm_fig2b_sweep_{sweep}.csv",
                                  n_trials=args.sweep_trials)
            summary = df.groupby(["value", "method"])[["ascore", "log_recon_error", "time"]].agg(["mean", "std"])
            print(summary)
