import time as _time
import numpy as np
from ._spm import spm_21sym
from ._nnls import nnls_batch
from .estimate_time import estimate_time



# input a list of datasets with shared features, return the tensor of stacked covariance matrices
def cov_tensor(df_list):
    covs = []
    for df in df_list:
        M = np.cov(df,rowvar=False)
        covs.append(M)
    T = np.stack(covs,axis=2)
    return T


def similarity_measures(A_ref, A_hat, matching="greedy"):
    """Match the columns of A_ref to columns of A_hat by |cosine similarity|.

    Columns are normalized first, so scale and sign do not matter.

    Parameters:
        A_ref (ndarray): p x r reference components (e.g. the true A).
        A_hat (ndarray): p x s estimated components.
        matching (str):
            "greedy" (default): the Ascore. Reference columns are taken in
                order; each is matched to its most similar A_hat column not
                yet used. Needs s >= r.
            "global": repeatedly matches the most similar remaining
                (reference, A_hat) pair, whichever reference column it is.
                Needs s >= r.
            "nonexclusive": each reference column is matched to its most
                similar A_hat column, and A_hat columns may be reused. Works
                for any s, including s < r.

    Returns:
        ascore (float): mean of `sims`.
        sims (ndarray): length-r |cosine similarity| of each reference column
            to its match, in A_ref's column order.
        matched (ndarray): length-r index of the A_hat column matched to each
            reference column.
    """
    A_ref = A_ref / np.linalg.norm(A_ref, axis=0, keepdims=True)
    A_hat = A_hat / np.linalg.norm(A_hat, axis=0, keepdims=True)
    C = np.abs(A_ref.T @ A_hat)
    r, s = C.shape

    if matching == "nonexclusive":
        matched = C.argmax(axis=1)
    elif matching in ("greedy", "global"):
        if s < r:
            raise ValueError(f"matching={matching!r} needs at least as many A_hat columns ({s}) "
                             f"as A_ref columns ({r}); use matching='nonexclusive'.")
        matched = np.zeros(r, dtype=int)
        remaining = list(range(s))
        if matching == "greedy":
            for i in range(r):
                j = int(np.argmax(C[i, remaining]))
                matched[i] = remaining.pop(j)
        else:
            pending = list(range(r))
            while pending:
                sub = C[np.ix_(pending, remaining)]
                i_rel, j_rel = np.unravel_index(np.argmax(sub), sub.shape)
                matched[pending.pop(i_rel)] = remaining.pop(j_rel)
    else:
        raise ValueError(f"unknown matching {matching!r}; use 'greedy', 'global' or 'nonexclusive'.")

    sims = C[np.arange(r), matched]
    return float(sims.mean()), sims, matched


def fit_tensor(T, r, verbose=True, nonneg="nnls", random_state=None):
    """
    Decompose a p x p x k covariance stack T into r shared components A
    (p x r) and nonnegative context loadings B (k x r), so that
    T[:, :, i] ~= A diag(B[i]) A^T.

    verbose (bool, default True): print time estimates, a progress bar and
      the actual times.
    nonneg (str): how B is made nonnegative once A is found.
      - "nnls" (default): for each context i, B[i] is the exact solution of
        min ||T[:, :, i] - A diag(b) A^T|| over b >= 0. Solved with one
        shared r x r Cholesky factorization plus one small NNLS problem per
        context (see _nnls.nnls_batch).
      - "clip": solve the same least-squares problem for all contexts at
        once without the b >= 0 constraint, then set negative entries to 0.
        Much cheaper, and equal to "nnls" when the unconstrained solution is
        already nonnegative. Otherwise the remaining entries of that row are
        not re-fit after clipping, so the fit is worse than "nnls".
    random_state (int, numpy Generator or None): seed for spm_21sym's random
      initializations, drawn from its own generator. None (default) draws
      from numpy's global random state, so np.random.seed(...) beforehand
      reproduces a run.

    Returns A, B.
    """
    if nonneg not in ("nnls", "clip"):
        raise ValueError(f"nonneg must be 'nnls' or 'clip', got {nonneg!r}")
    m, _, n = T.shape

    if verbose:
        est = estimate_time(m, n, r)
        print(f"fit_tensor: p={m}, k={n}, r={r}")
        print(f"  estimated t_decompose: {est['t_decompose']:.2f}s "
              f"(typically {est['t_decompose_low']:.2f}-{est['t_decompose_high']:.2f}s)")
        if nonneg == "nnls":
            print(f"  estimated t_nnls:      {est['t_nnls']:.2f}s "
                  f"(typically {est['t_nnls_low']:.2f}-{est['t_nnls_high']:.2f}s)")
            print(f"  estimated t_total:     {est['t_total']:.2f}s "
                  f"(typically {est['t_total_low']:.2f}-{est['t_total_high']:.2f}s)")
        print("  (real/noisy data can run well beyond this range -- size-only estimate)")

    t0 = _time.perf_counter()
    if nonneg == "nnls":
        A, _ = spm_21sym(T, r, verbose=verbose, random_state=random_state)
    else:
        A, B_lsq = spm_21sym(T, r, verbose=verbose, lsq_refine='B', random_state=random_state)
    t_decompose_actual = _time.perf_counter() - t0
    if verbose:
        print(f"  actual t_decompose:    {t_decompose_actual:.2f}s")

    if nonneg == "clip":
        B = np.maximum(B_lsq, 0)
        if verbose:
            print(f"  actual t_total:        {t_decompose_actual:.2f}s "
                  f"(nonneg='clip': least-squares B clipped at 0, no NNLS solve)")
    else:
        # Khatri-Rao product A ⊙ A: column j is vec(a_j a_j^T)
        A_kr = (A.reshape((-1, 1, r)) * A.reshape((1, -1, r))).reshape(m**2, r)
        t0 = _time.perf_counter()
        B = nnls_batch(A_kr, T, r, n)
        t_nnls_actual = _time.perf_counter() - t0
        if verbose:
            print(f"  actual t_nnls:         {t_nnls_actual:.2f}s")
            print(f"  actual t_total:        {t_decompose_actual + t_nnls_actual:.2f}s")

    return A, B


def fit_covariance(cov_list, r, verbose=True, nonneg="nnls", random_state=None):
    """
    Fit MCPCA from covariance matrices alone, one p x p matrix per context.

    Stacks them into a p x p x k tensor and calls fit_tensor; the other
    arguments are as there. Use this when only second-order statistics are
    available, e.g. when raw data cannot be shared.

    Returns A (p x r), B (k x r).
    """
    mats = [np.asarray(C, dtype=float) for C in cov_list]
    if len(mats) == 0:
        raise ValueError("cov_list is empty.")
    p = mats[0].shape[0]
    for i, C in enumerate(mats):
        if C.shape != (p, p):
            raise ValueError(f"cov_list[{i}] has shape {C.shape}; expected ({p}, {p}).")
        if not np.allclose(C, C.T):
            raise ValueError(f"cov_list[{i}] is not symmetric.")
    return fit_tensor(np.stack(mats, axis=2), r, verbose=verbose, nonneg=nonneg,
                      random_state=random_state)


if __name__ == '__main__':
    ## TEST 
    M1 = np.diag([1,2])
    M2 = np.diag([2,1])
    A,B = fit_covariance([M1, M2], 2)
    print(A)
    print(B)
