"""
Does tensor noise level change the p/k/r timing scaling?

Reuses the exact (p, r, k) factorization scheme from benchmark_pkr_grid.py
(ratio=0.20, p in {60, 120, 180}) across 5 exact p*k*r target levels,
each rerun at 5 noise levels spanning a 2000x range (1e-4 through
2e-1), 5 independent repeats per (config, noise level) -- 375 runs. The
top level, 2e-1, was added to match the ~20-25% reconstruction relative
error actually measured on real data (real MNIST digits: 21.9%; the
real human/monkey covariance tensor: 25.7% -- see the artifact) --
noise_rel in this injection scheme maps almost 1:1 onto reconstruction
relative error (measured: noise_rel=0.2 -> rel_error~0.195), so the
first four levels (1e-4..1e-1) were all well inside the near-exact-rank
regime the earlier synthetic proxies lived in, nowhere near what real
data actually looks like.

Since r = p/5 is fixed by the ratio while p varies, each (target, p)
pair gives a distinct p*k*r^2 even at a fixed p*k*r target -- so this
covers 15 distinct p*k*r^2 values, not just 5.

Backs the noise-sensitivity panel at
https://claude.ai/code/artifact/87c51fec-6502-49ba-81da-ecee03aaf5f6,
analyzed there with a one-way ANOVA per config (Benjamini-Hochberg
corrected across all 15) rather than a qualitative "lines look
similar" read -- an earlier, underpowered version of this experiment
(2 repeats, 2 target levels) claimed "no trend" without a real test
behind it; this is the properly-powered replacement.

Same incremental-save/resume behavior as benchmark_pkr_grid.py.

Two corrections from the original version of this script (preserved as
pkr_noise_results_maxiter300.csv): (1) it never picked up MCPCA_core's
_nnls_batch optimization and was still timing the old per-context
nnls() loop; (2) it used a reduced maxiter=300, ntries=1 budget rather
than spm_21sym's true defaults. Both fixed here to match
benchmark_pkr_grid.py and actual production code.
"""
import sys
import os
import csv
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from mcpca.SPM21 import spm_21sym
from mcpca.MCPCA_core import _nnls_batch
from mcpca.myutils import khatri_rao_power

N_REPEATS = 5

RATIO = "0.20"
P_VALUES = [60, 120, 180]
TARGETS = [25920, 103680, 311040, 1010880, 3006720]
NOISE_LEVELS = [1e-4, 1e-3, 1e-2, 1e-1, 2e-1]

OUT_PATH = os.path.join(os.path.dirname(__file__), "pkr_noise_results.csv")
FIELDNAMES = ["p", "r", "ratio", "k", "pkr", "target", "noise_rel", "rep",
              "t_svd", "t_nnls", "t_total", "rel_error", "seed"]


def shape_pkr(target, p, num=1, den=5):  # ratio=0.20=1/5
    r = p * num // den
    k = target // (p * r)
    assert p * r * k == target
    return p, r, k


def make_tensor(p, k, r, rng, noise_rel):
    A = rng.standard_normal((p, r))
    B = np.abs(rng.standard_normal((k, r)))  # NNLS needs B >= 0
    T = np.dot(khatri_rao_power(A, 2), B.T).reshape(p, p, k)
    N = rng.standard_normal((p, p, k))
    N = N + N.transpose(1, 0, 2)
    T = T + noise_rel * np.linalg.norm(T) / np.linalg.norm(N) * N
    return T


def decompose_timed(T, r):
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
    T_hat = np.dot(khatri_rao_power(A, 2), B.T).reshape(T.shape)
    return np.linalg.norm(T_hat - T) / np.linalg.norm(T)


def load_done():
    done = set()
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, newline="") as f:
            for row in csv.DictReader(f):
                done.add((int(row["p"]), int(row["target"]), float(row["noise_rel"]), int(row["rep"])))
    return done


def main():
    done = load_done()
    if done:
        print(f"Resuming: {len(done)} runs already in {OUT_PATH}", flush=True)

    write_header = not os.path.exists(OUT_PATH)
    f = open(OUT_PATH, "a", newline="")
    writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
    if write_header:
        writer.writeheader()
        f.flush()

    seed_counter = 0
    for target in TARGETS:
        for p in P_VALUES:
            p_, r, k = shape_pkr(target, p)
            for noise_rel in NOISE_LEVELS:
                for rep in range(N_REPEATS):
                    key = (p, target, noise_rel, rep)
                    seed = seed_counter
                    seed_counter += 1
                    if key in done:
                        continue

                    rng = np.random.default_rng(seed)
                    T = make_tensor(p, k, r, rng, noise_rel)
                    A, B, t_svd, t_nnls = decompose_timed(T, r)
                    err = relative_error(T, A, B)

                    row = dict(p=p, r=r, ratio=RATIO, k=k, pkr=p * r * k, target=target,
                               noise_rel=noise_rel, rep=rep, t_svd=t_svd, t_nnls=t_nnls,
                               t_total=t_svd + t_nnls, rel_error=err, seed=seed)
                    writer.writerow(row)
                    f.flush()

                    print(f"p={p:4d} r={r:3d} k={k:6d} target={target:>10d} "
                          f"noise={noise_rel:.0e} rep={rep}  "
                          f"t_svd={t_svd:8.3f}s  t_nnls={t_nnls:8.3f}s  rel_err={err:.3e}", flush=True)

    f.close()
    print("Done ->", OUT_PATH)


if __name__ == "__main__":
    main()
