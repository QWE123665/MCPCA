"""
Estimate spm_21sym / MCPCA_decompose's runtime for a given (p, k, r),
before running it.

Fit on 344 real timing observations spanning p=60..1960, k=3..55548,
r=2..100: the main synthetic grid (216 pts, near-exact-rank, low noise),
the reallike trajectories (75 pts), the noise-matched synthetic sweep
(36 pts, calibrated to real datasets' own reconstruction error), and the
6 real datasets themselves (17 per-trial observations) -- see the "Exact
SVD vs NNLS Scaling" artifact for how each of these was built.

This is a log-log power-law fit (log(t) = a*log(p) + b*log(k) +
c*log(r) + d), not the O(p*k*r^2) + O(p^2*k) additive form derived from
the code -- that physically-motivated form was tried first and fit
*worse* (median relative error ~70% vs ~40% here). The reason isn't a
fitting problem: actual runtime depends on how many power-method
iterations a given tensor needs to converge, which depends on how
cleanly separated its components are (noise level, real vs synthetic
structure) -- not on (p, k, r) alone. We showed directly elsewhere that
real datasets run 2-12x slower than synthetic data at the identical
(p, k, r) and matched reconstruction error, so no function of (p, k, r)
alone can be a precise predictor. This gives the best available point
estimate plus an honest empirical range, not a guarantee.
"""
import numpy as np

# log10(t) = COEF[0]*log10(p) + COEF[1]*log10(k) + COEF[2]*log10(r) + COEF[3]
_COEF_DECOMPOSE = (1.163832793360462, 0.5614377785624919, 1.53891891454659, -5.530419622862416)
_COEF_NNLS = (0.6849811390563382, 0.7134948908471356, 1.4818970944961887, -5.269804870078834)

# Empirical actual/predicted ratio at the 5th/95th percentile across
# the 344 fitted observations -- the point estimate's median ratio is
# ~1.0x (unbiased), but 10% of runs fall outside this band, and the
# worst individual cases go further still: perturb-seq (p=100,k=478,
# r=30) ran 10-14x over its own point estimate, and the true max
# observed ratio was 22x (a tiny p=100,k=3,r=3 config, where absolute
# times are a few milliseconds and small timing noise becomes a huge
# relative ratio). Treat "high" as typical-worst-case, not an
# absolute ceiling -- see the module docstring.
_RATIO_LO, _RATIO_HI = 0.31, 2.9


def _power_law(p, k, r, coef):
    a, b, c, d = coef
    return 10 ** (a * np.log10(p) + b * np.log10(k) + c * np.log10(r) + d)


def estimate_time(p, k, r):
    """Estimate wall-clock time (seconds) for spm_21sym + the batched
    NNLS step at true production defaults (maxiter=5000, ntries=3),
    default-threaded BLAS, for a tensor of shape (p, p, k) at rank r.

    Returns a dict with a point estimate and an empirical low/high range
    for both t_decompose and t_nnls, plus their sum. The range covers
    the 5th-95th percentile of actual/predicted ratios observed in the
    344-point fitting dataset -- it is not a statistical confidence
    interval, and real timing depends on the tensor's own noise/
    structure in a way (p, k, r) alone can't capture. Known-hard cases
    (real, noisy, or weakly-separated data -- e.g. this project's own
    perturb-seq dataset) ran up to ~14x over their point estimate, past
    even this range; treat "high" as typical-worst-case, not a ceiling.
    """
    if p <= 0 or k <= 0 or r <= 0:
        raise ValueError("p, k, r must all be positive")
    if r > p:
        raise ValueError(f"r ({r}) must not exceed p ({p})")

    t_decompose = _power_law(p, k, r, _COEF_DECOMPOSE)
    t_nnls = _power_law(p, k, r, _COEF_NNLS)

    return dict(
        p=p, k=k, r=r,
        t_decompose=t_decompose, t_decompose_low=t_decompose * _RATIO_LO, t_decompose_high=t_decompose * _RATIO_HI,
        t_nnls=t_nnls, t_nnls_low=t_nnls * _RATIO_LO, t_nnls_high=t_nnls * _RATIO_HI,
        t_total=t_decompose + t_nnls,
        t_total_low=(t_decompose + t_nnls) * _RATIO_LO, t_total_high=(t_decompose + t_nnls) * _RATIO_HI,
    )


def print_estimate(p, k, r):
    """Human-readable version of estimate_time, e.g. for a CLI/notebook
    warning before a large decompose() call."""
    est = estimate_time(p, k, r)
    print(f"Estimated time for p={p}, k={k}, r={r} (default-threaded BLAS, true defaults):")
    print(f"  t_decompose: {est['t_decompose']:.2f}s (typically {est['t_decompose_low']:.2f}-{est['t_decompose_high']:.2f}s)")
    print(f"  t_nnls:      {est['t_nnls']:.2f}s (typically {est['t_nnls_low']:.2f}-{est['t_nnls_high']:.2f}s)")
    print(f"  t_total:     {est['t_total']:.2f}s (typically {est['t_total_low']:.2f}-{est['t_total_high']:.2f}s)")
    print("  Note: real/noisy data can run well beyond this range (up to ~14x observed) --")
    print("  size-only estimates can't capture how hard a tensor is to converge on.")
    return est


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 4:
        print_estimate(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
    else:
        print("usage: python -m mcpca.estimate_time <p> <k> <r>")
