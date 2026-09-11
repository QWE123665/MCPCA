"""
Robustness diagnostics for an MCPCA rank-r decomposition A, _ = spm_21sym(T, r).

Three checks, each returning a per-component similarity score in [0,1],
combined into one per-component pass/fail:

1. check_multi_init -- rerun spm_21sym n_init times (independent random
   restarts). A component that represents a genuine feature of T should
   reappear near-identically every time; one that's an artifact of a
   particular initialization won't.
2. check_rank_plus -- decompose at rank r+n_extra as well as r, and see
   whether each of the r components is still present among the larger
   decomposition's components. A component that only exists because r
   was chosen too large (or too small) for the data should fail to
   reappear cleanly once given room to split/merge.
3. check_bootstrap -- resample each context's underlying observations
   with replacement, rebuild T, and redecompose. A component driven by
   a handful of outlier samples rather than real structure should be
   unstable across resamples.

Each check reports the WORST (minimum) greedy-matched |cosine
similarity| observed for that component across all repeats/comparisons
-- not a mean, so a single bad repeat is enough to flag it.
robustness_report combines all three by taking the elementwise minimum
and thresholding (default 0.85): a component passes only if every check
independently found it stable.
"""
import numpy as np

from .SPM21 import spm_21sym
from .MCPCA_core import cov_tensor


def greedy_match(A_ref, A_hat):
    """Match each column of A_ref to its best (highest |cosine
    similarity|) unused column of A_hat, greedily by descending
    similarity -- the same "norm_reorder_cosine_sim"-style matching used
    elsewhere in this repo (benchmarks/benchmark_algorithm_comparison.py's
    greedy_ascore), but returning the full per-component array and match
    indices instead of collapsing to one mean.

    Assigns globally-best-first (across all remaining (ref, hat) pairs),
    not ref-column-order-first, so results don't depend on how A_ref's
    columns happen to be ordered. Equivalent to greedy_ascore when A_hat
    has exactly r columns; this generalizes to A_hat having more columns
    than A_ref (the rank_plus check), where order-independence matters.

    Parameters
    ----------
    A_ref : (p, r) array -- the reference set of components.
    A_hat : (p, r_hat) array, r_hat >= r -- the set to match against.

    Returns
    -------
    sims : (r,) array, sims[i] = cosine similarity of A_ref[:,i] to its match.
    matched_idx : (r,) int array of column indices into A_hat.
    """
    r = A_ref.shape[1]
    A_ref_n = A_ref / np.linalg.norm(A_ref, axis=0, keepdims=True)
    A_hat_n = A_hat / np.linalg.norm(A_hat, axis=0, keepdims=True)
    C = np.abs(A_ref_n.T @ A_hat_n)  # (r, r_hat)

    sims = np.zeros(r)
    matched_idx = np.zeros(r, dtype=int)
    pending = set(range(r))
    remaining = set(range(A_hat_n.shape[1]))
    while pending:
        sub = C[np.ix_(list(pending), list(remaining))]
        i_rel, j_rel = np.unravel_index(np.argmax(sub), sub.shape)
        i = list(pending)[i_rel]
        j = list(remaining)[j_rel]
        sims[i] = C[i, j]
        matched_idx[i] = j
        pending.discard(i)
        remaining.discard(j)
    return sims, matched_idx


def check_multi_init(T, r, n_init=20, seed=0, **spm_kwargs):
    """Rerun spm_21sym n_init times at rank r with independent random
    restarts (spm_21sym draws its own random Ak/Bk internally off
    numpy's global RNG, so each run is reseeded externally). Returns
    each component's worst matched similarity to the first run, across
    all n_init-1 comparisons.
    """
    runs = []
    for i in range(n_init):
        np.random.seed(seed + i)
        A, _ = spm_21sym(T, r, **spm_kwargs)
        runs.append(A)

    ref = runs[0]
    worst = np.ones(r)
    for A in runs[1:]:
        sims, _ = greedy_match(ref, A)
        worst = np.minimum(worst, sims)
    return worst


def check_rank_plus(T, r, n_extra=5, seed=0, **spm_kwargs):
    """Decompose at rank r (reference) and rank r+n_extra (larger), and
    check whether each of the r reference components is still findable
    among the larger decomposition's columns.
    """
    np.random.seed(seed)
    A_ref, _ = spm_21sym(T, r, **spm_kwargs)
    np.random.seed(seed)
    A_big, _ = spm_21sym(T, r + n_extra, **spm_kwargs)
    sims, _ = greedy_match(A_ref, A_big)
    return sims


def check_bootstrap(df_list, r, n_boot=20, seed=0, **spm_kwargs):
    """Resample each context's underlying observations with replacement
    (same n_i, drawn from that context's own rows), rebuild T via
    cov_tensor, and redecompose. Returns each component's worst matched
    similarity to the reference (built from the real, unresampled data),
    across all n_boot bootstrap replicates.

    df_list must be the same input cov_tensor takes: a list of k
    (n_i, p) sample matrices, one per context -- the pre-covariance
    data, not T itself. A covariance matrix alone can't be bootstrapped
    in the usual sense; you need the observations that produced it.
    """
    T_ref = cov_tensor(df_list)
    np.random.seed(seed)
    A_ref, _ = spm_21sym(T_ref, r, **spm_kwargs)

    rng = np.random.default_rng(seed)
    worst = np.ones(r)
    for b in range(n_boot):
        boot_list = []
        for X in df_list:
            X = np.asarray(X)
            n_i = X.shape[0]
            idx = rng.integers(0, n_i, size=n_i)
            boot_list.append(X[idx])
        T_boot = cov_tensor(boot_list)
        np.random.seed(seed + 1 + b)
        A_boot, _ = spm_21sym(T_boot, r, **spm_kwargs)
        sims, _ = greedy_match(A_ref, A_boot)
        worst = np.minimum(worst, sims)
    return worst


def robustness_report(T, r, df_list=None, n_init=20, n_extra=5, n_boot=20,
                       threshold=0.85, seed=0, **spm_kwargs):
    """Run all three checks and combine them: for each component, take
    the minimum similarity observed across every check that ran, then
    flag the component as robust only if that overall minimum clears
    `threshold`.

    df_list (the per-context sample matrices, see check_bootstrap) is
    optional -- if omitted, the bootstrap check is skipped (T alone
    can't be bootstrapped) and the combined score reflects only the
    multi-init and rank-plus checks.

    Returns a dict with the per-component arrays from each check,
    the combined minimum, the pass/fail boolean array, and counts.
    """
    init_sims = check_multi_init(T, r, n_init=n_init, seed=seed, **spm_kwargs)
    rank_sims = check_rank_plus(T, r, n_extra=n_extra, seed=seed, **spm_kwargs)
    combined = np.minimum(init_sims, rank_sims)

    boot_sims = None
    if df_list is not None:
        boot_sims = check_bootstrap(df_list, r, n_boot=n_boot, seed=seed, **spm_kwargs)
        combined = np.minimum(combined, boot_sims)

    passes = combined >= threshold
    return dict(
        init_sims=init_sims, rank_sims=rank_sims, boot_sims=boot_sims,
        combined=combined, passes=passes, threshold=threshold,
        n_pass=int(passes.sum()), n_total=r,
    )
