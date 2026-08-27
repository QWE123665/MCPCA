"""
For a grid of target p*k*r products, time the *entire* MCPCA tensor
decomposition (A via spm_21sym's SVD + power method, then B via the
per-context NNLS solve -- i.e. exactly what MCPCA_decompose does) for
several different (p, k, r) shapes that all hit roughly the same
product, always keeping r <= p.

Three shapes per target, at fixed (p, r) and k = target / (p*r) doing
all the growing:
  - "thin"   p=120, r=10  (r/p = 0.08)
  - "medium" p=150, r=30  (r/p = 0.20)
  - "wide"   p=150, r=68  (r/p = 0.45)

p and r are held fixed (not grown with the target) *by design*: the B
step (NNLS, once per context) solves against A_kr, a (p^2 x r) matrix,
and its cost turns out to grow explosively in both p and r -- e.g. one
NNLS call at p=200, r=199 measured ~5 seconds, vs. ~6ms at r=10. That
makes r close to p (a "square" shape) impractical to benchmark at any
interesting size: it's dominated by NNLS cost that has nothing to do
with p*k*r scaling. Keeping p and r fixed per shape and letting k
absorb the growth keeps every point's per-call NNLS cost bounded while
still giving several genuinely different (p, k, r) triples -- with
different p/r ratios -- for each target product.

As a side product, also records the relative reconstruction error
||T_hat - T||_F / ||T||_F, so the benchmark doubles as a sanity check
that the decomposition is actually converging at every size, not just
running fast.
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

# (p, r) fixed per shape; k = target / (p*r) does all the growing. See
# module docstring for why p, r are not grown with the target.
#
# "wide" caps out at a lower max target: NNLS cost is dominated by r
# (see docstring), and even measured alone (outside the full sweep) a
# single call at p=150, r=68 was still running past 5 minutes -- not
# worth spending on one point. It still covers 2 decades of pkr.
SHAPES = {
    "thin (r/p=0.08)": dict(p=120, r=10, max_target=1e7),
    "medium (r/p=0.20)": dict(p=150, r=30, max_target=1e7),
    "wide (r/p=0.45)": dict(p=150, r=68, max_target=1e5),
}

TARGETS = [1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7]


def shape_pkr(target, p, r):
    k = max(1, round(target / (p * r)))
    return p, k, r


def make_tensor(p, k, r, rng, noise_rel=1e-4):
    A = rng.standard_normal((p, r))
    # B (context loadings) must be non-negative: MCPCA_decompose fits B via
    # NNLS, and a tensor built from signed B is not in that model's range
    # (fitting it would show a large, iteration-independent residual that
    # is a modeling mismatch, not a convergence problem).
    B = np.abs(rng.standard_normal((k, r)))
    T = np.dot(khatri_rao_power(A, 2), B.T).reshape(p, p, k)
    N = rng.standard_normal((p, p, k))
    N = N + N.transpose(1, 0, 2)
    T = T + noise_rel * np.linalg.norm(T) / np.linalg.norm(N) * N
    return T


def decompose(T, r):
    """Exactly what MCPCA_decompose does (A via spm_21sym, B via
    per-context NNLS), but with a controlled iteration budget."""
    p = T.shape[0]
    n = T.shape[2]
    A, _ = spm_21sym(T, r, maxiter=MAXITER, ntries=NTRIES, gradtol=GRADTOL, ftol=FTOL)
    A_kr = (A.reshape((-1, 1, r)) * A.reshape((1, -1, r))).reshape(p * p, r)
    B = np.zeros((n, r))
    for i in range(n):
        b_i, _ = nnls(A_kr, T[:, :, i].flatten())
        B[i, :] = b_i
    return A, B


def relative_error(T, A, B):
    r = A.shape[1]
    T_hat = np.dot(khatri_rao_power(A, 2), B.T).reshape(T.shape)
    return np.linalg.norm(T_hat - T) / np.linalg.norm(T)


def main():
    rng = np.random.default_rng(0)
    rows = []

    for target in TARGETS:
        for shape_name, cfg in SHAPES.items():
            if target > cfg["max_target"]:
                continue
            p, k, r = shape_pkr(target, cfg["p"], cfg["r"])
            T = make_tensor(p, k, r, rng)

            t0 = time.perf_counter()
            A, B = decompose(T, r)
            elapsed = time.perf_counter() - t0

            err = relative_error(T, A, B)
            pkr = p * k * r

            rows.append(dict(target=target, shape=shape_name, p=p, k=k, r=r,
                              pkr=pkr, time=elapsed, rel_error=err))
            print(f"target={target:>10.0f}  [{shape_name:16s}]  "
                  f"p={p:5d} k={k:6d} r={r:4d} pkr={pkr:>10d}  "
                  f"time={elapsed:8.3f}s  rel_err={err:.4f}", flush=True)

    out_path = os.path.join(os.path.dirname(__file__), "pkr_shapes_results.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["target", "shape", "p", "k", "r", "pkr", "time", "rel_error"])
        writer.writeheader()
        writer.writerows(rows)
    print("Wrote", out_path)


if __name__ == "__main__":
    main()
