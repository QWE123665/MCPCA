"""
For a grid of target p*k*r products, time the *entire* MCPCA tensor
decomposition -- but with the two phases timed *separately*:
  - t_svd:  spm_21sym(T, r)  (partial-SVD + power-method deflation -> A)
  - t_nnls: the per-context NNLS loop that solves for B given A

across a full factorial grid of shapes:
  - p in {80, 150, 250}
  - r/p ratio in {0.05, 0.15, 0.30}  ->  r = round(ratio * p)
  - k = target / (p * r), i.e. k absorbs all the growth toward the
    target product (see benchmark_pkr_shapes.py's docstring for why:
    NNLS cost is dominated by p and r, not by the product, so growing
    p or r with the target makes the largest points impractically slow)

Varying p and r/p *independently* (rather than picking a few fixed
(p, r) pairs) lets p's and r's contributions to cost be fit as separate
exponents instead of being confounded through a single free ratio.

Each (shape, target) point is run N_REPEATS times, *redrawing* a fresh
random tensor (new A, B, noise) each time -- not just re-timing the
same tensor -- because NNLS's active-set iteration count is
instance-dependent and can jump discretely between runs (found in
exploratory testing: fitting a p-only power law from a single instance
per point gave an unstable exponent that didn't replicate on a rerun).
Repeated draws let us report a distribution, not a single noisy number.

The tensor itself: exactly rank-r by construction (khatri_rao_power(A,2)
@ B.T, B non-negative since NNLS requires B >= 0), plus a tiny
(1e-4 relative) symmetric perturbation -- just enough that ARPACK's
Lanczos solver doesn't hit the pathological slow-convergence case of an
exactly-low-rank matrix. This is NOT a realistic noise/SNR model; it's
a near-exact tensor for isolating pure timing behavior. rel_error is
recorded as a side product / correctness check, not a noise study.

Some (p, ratio) shapes are capped to a lower max target -- see
SHAPES below -- because NNLS cost explodes with both p and r, and a
handful of the largest-p/largest-ratio/largest-target corners are not
worth the wall-clock time for a single data point.
"""
import sys
import os
import time
import csv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from scipy.optimize import nnls
from mcpca.SPM21 import spm_21sym
from mcpca.myutils import khatri_rao_power

MAXITER = 300
NTRIES = 1
GRADTOL = 1e-10
FTOL = 1e-2
NOISE_REL = 1e-4
N_REPEATS = 3

P_VALUES = [80, 150, 250]
RATIOS = [0.05, 0.15, 0.30]
TARGETS = [1e4, 1e5, 1e6, 1e7]

# Per-(p, ratio) max target. Default 1e7 (full range); overridden below
# for the corners where r gets large enough that NNLS makes bigger
# targets impractical (see module docstring). Tuned from the per-call
# NNLS cost measurements in the prior round (~p^2-ish, ~r^2-ish).
MAX_TARGET_OVERRIDES = {
    (250, 0.15): 1e6,
    (80, 0.30): 1e6,
    (150, 0.30): 1e5,
    (250, 0.30): 1e4,
}


def shapes():
    for p in P_VALUES:
        for ratio in RATIOS:
            r = max(1, min(p, round(ratio * p)))
            max_target = MAX_TARGET_OVERRIDES.get((p, ratio), 1e7)
            yield dict(p=p, r=r, ratio=ratio, max_target=max_target)


def shape_pkr(target, p, r):
    k = max(1, round(target / (p * r)))
    return p, k, r


def make_tensor(p, k, r, rng, noise_rel=NOISE_REL):
    A = rng.standard_normal((p, r))
    B = np.abs(rng.standard_normal((k, r)))  # NNLS needs B >= 0
    T = np.dot(khatri_rao_power(A, 2), B.T).reshape(p, p, k)
    N = rng.standard_normal((p, p, k))
    N = N + N.transpose(1, 0, 2)
    T = T + noise_rel * np.linalg.norm(T) / np.linalg.norm(N) * N
    return T


def decompose_timed(T, r):
    """Same as MCPCA_decompose, but timing the SVD/power-method phase
    (A) and the NNLS phase (B) separately."""
    p = T.shape[0]
    n = T.shape[2]

    t0 = time.perf_counter()
    A, _ = spm_21sym(T, r, maxiter=MAXITER, ntries=NTRIES, gradtol=GRADTOL, ftol=FTOL)
    t_svd = time.perf_counter() - t0

    A_kr = (A.reshape((-1, 1, r)) * A.reshape((1, -1, r))).reshape(p * p, r)
    B = np.zeros((n, r))
    t0 = time.perf_counter()
    for i in range(n):
        b_i, _ = nnls(A_kr, T[:, :, i].flatten())
        B[i, :] = b_i
    t_nnls = time.perf_counter() - t0

    return A, B, t_svd, t_nnls


def relative_error(T, A, B):
    T_hat = np.dot(khatri_rao_power(A, 2), B.T).reshape(T.shape)
    return np.linalg.norm(T_hat - T) / np.linalg.norm(T)


def main():
    rows = []
    seed_counter = 0

    for shape in shapes():
        p, r, ratio, max_target = shape["p"], shape["r"], shape["ratio"], shape["max_target"]
        for target in TARGETS:
            if target > max_target:
                continue
            p_, k, r_ = shape_pkr(target, p, r)
            pkr = p_ * k * r_

            for rep in range(N_REPEATS):
                rng = np.random.default_rng(seed_counter)
                seed_counter += 1

                T = make_tensor(p_, k, r_, rng)
                A, B, t_svd, t_nnls = decompose_timed(T, r_)
                err = relative_error(T, A, B)

                rows.append(dict(p=p_, r=r_, ratio=ratio, k=k, pkr=pkr, rep=rep,
                                  t_svd=t_svd, t_nnls=t_nnls, t_total=t_svd + t_nnls,
                                  rel_error=err))
                print(f"p={p_:4d} r={r_:3d} (ratio={ratio:.2f}) k={k:6d} pkr={pkr:>10d} "
                      f"rep={rep}  t_svd={t_svd:8.3f}s  t_nnls={t_nnls:8.3f}s  "
                      f"total={t_svd+t_nnls:8.3f}s  rel_err={err:.2e}", flush=True)

    out_path = os.path.join(os.path.dirname(__file__), "pkr_grid_results.csv")
    with open(out_path, "w", newline="") as f:
        fieldnames = ["p", "r", "ratio", "k", "pkr", "rep", "t_svd", "t_nnls", "t_total", "rel_error"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print("Wrote", out_path)


if __name__ == "__main__":
    main()
