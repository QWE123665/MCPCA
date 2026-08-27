"""
Benchmark: wall time of a full spm_21sym tensor decomposition (SVD +
power-method refinement of every one of the r components), before vs.
after replacing the full SVD with a partial SVD.

We build synthetic rank-r tensors (plus a little noise) so the power
method converges quickly and reliably (real data is noisy and would
need much larger maxiter / more retries to converge, which would swamp
the timing with algorithm-tuning noise rather than measuring the
complexity we changed). The noise matters beyond realism: an *exactly*
rank-r tensor has exactly-zero trailing singular values, and ARPACK's
Lanczos iteration (used by partial_svd) converges pathologically
slowly hunting for r well-separated triplets right at that boundary --
minutes instead of seconds. A small perturbation avoids that
degenerate case, same as any real (measured) covariance tensor would.

Two implementations of spm_21sym are compared:
  - "full":    unconditionally uses scipy.linalg.svd (the original code)
  - "partial": uses the new partial_svd() top-r SVD

Both are otherwise identical (same power_method_iteration, same
deflation) -- this isolates the effect of the SVD change on total
decomposition time.
"""
import sys
import os
import time
import csv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from mcpca.SPM21 import spm_21sym
from mcpca.myutils import khatri_rao_power

REPEATS = 1
# Keep the power method itself cheap and comparable across sizes: one
# random start (ntries=1) and a modest, fixed iteration budget. This
# means we are NOT timing "run to full numerical convergence" (which
# depends on conditioning, not just size) -- we're timing the cost of
# doing a fixed amount of algorithmic work at each size, which is what
# the O(...) complexity claim is about.
MAXITER = 50


def make_lowrank_tensor(p, k, r, rng, noise_rel=1e-4):
    A = rng.standard_normal((p, r))
    B = rng.standard_normal((k, r))
    T = np.dot(khatri_rao_power(A, 2), B.T).reshape(p, p, k)
    # Small symmetric perturbation so trailing singular values aren't
    # exactly zero (see module docstring).
    N = rng.standard_normal((p, p, k))
    N = N + N.transpose(1, 0, 2)
    T = T + noise_rel * np.linalg.norm(T) / np.linalg.norm(N) * N
    return T


def best_time(fn, *args, **kwargs):
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn(*args, **kwargs)
        times.append(time.perf_counter() - t0)
    return min(times)


def bench_point(p, k, r, rng, rows, tag):
    T = make_lowrank_tensor(p, k, r, rng)

    t_partial = best_time(spm_21sym, T, r, maxiter=MAXITER, ntries=1, gradtol=1e-300, ftol=1e-300)
    t_full = best_time(spm_21sym, T, r, maxiter=MAXITER, ntries=1, gradtol=1e-300, ftol=1e-300,
                        _force_full_svd=True)

    pkr = p * k * r
    rows.append(dict(sweep=tag, p=p, k=k, r=r, pkr=pkr, method="full", time=t_full))
    rows.append(dict(sweep=tag, p=p, k=k, r=r, pkr=pkr, method="partial", time=t_partial))
    print(f"[{tag}] p={p:5d} k={k:5d} r={r:4d} pkr={pkr:10d}  "
          f"full={t_full:8.3f}s  partial={t_partial:8.4f}s  speedup={t_full/t_partial:7.1f}x",
          flush=True)


def main():
    rng = np.random.default_rng(0)
    rows = []

    p0, k0, r0 = 200, 300, 20

    for p in [50, 75, 100, 150, 200, 300, 400]:
        bench_point(p, k0, r0, rng, rows, "vary_p")

    for k in [20, 50, 100, 200, 300, 600, 1200, 2000]:
        bench_point(p0, k, r0, rng, rows, "vary_k")

    # Stops at r=80 (< p0/2): pushing r close to p makes partial_svd's
    # ARPACK solver ask for most of the spectrum, which is exactly the
    # regime partial_svd() falls back to a full SVD for (r >= m - 1) --
    # and near that boundary but not past it, ARPACK's Lanczos iteration
    # can take a very long time to converge (minutes, not seconds) for a
    # single point. Not representative of intended usage (r << p).
    for r in [5, 10, 20, 40, 80]:
        bench_point(p0, k0, r, rng, rows, "vary_r")

    for p, k, r in [
        (60, 30, 5), (80, 60, 10), (100, 100, 15), (120, 150, 20),
        (150, 200, 25), (180, 300, 30), (200, 500, 35), (220, 800, 40),
        (250, 1200, 45), (280, 1800, 50),
    ]:
        bench_point(p, k, r, rng, rows, "pkr_sweep")

    out_path = os.path.join(os.path.dirname(__file__), "decompose_benchmark_results.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sweep", "p", "k", "r", "pkr", "method", "time"])
        writer.writeheader()
        writer.writerows(rows)
    print("Wrote", out_path)


if __name__ == "__main__":
    main()
