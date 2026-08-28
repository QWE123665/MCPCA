"""
Does tensor noise level change the p/k/r timing scaling?

Reuses the exact (p, r, k) factorization scheme from benchmark_pkr_grid.py
(ratio=0.20, p in {60, 120, 180}) across 5 exact p*k*r target levels,
each rerun at 4 noise levels spanning a 1000x range (1e-4 through
1e-1), 5 independent repeats per (config, noise level) -- 300 runs.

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
"""
import sys
import os
import csv
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from scipy.optimize import nnls
from mcpca.SPM21 import spm_21sym
from mcpca.myutils import khatri_rao_power

MAXITER = 300
NTRIES = 1
GRADTOL = 1e-10
FTOL = 1e-2
N_REPEATS = 5

RATIO = "0.20"
P_VALUES = [60, 120, 180]
TARGETS = [25920, 103680, 311040, 1010880, 3006720]
NOISE_LEVELS = [1e-4, 1e-3, 1e-2, 1e-1]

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
