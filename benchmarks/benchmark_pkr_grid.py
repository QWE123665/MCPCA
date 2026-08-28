"""
Factorial pkr grid: every (p, r, k) triple is an EXACT integer
factorization of its target product -- no rounding, no drift.

Times spm_21sym (t_svd) and the NNLS step (t_nnls) separately, so the
two steps' scaling in p, k, r can be fit independently. Backs the main
scaling panels at https://claude.ai/code/artifact/87c51fec-6502-49ba-81da-ecee03aaf5f6

t_nnls uses MCPCA_core's _nnls_batch (the shared-Gram-matrix
optimization), matching current production code -- NOT the original
per-context nnls() loop the numbers in this file's predecessor,
pkr_grid_results_preopt.csv, were measured with. See that file /
the artifact's "batched NNLS" section for the ~50-70x speedup this
produces on the same grid.

spm_21sym is called with NO overridden kwargs -- true production
defaults (maxiter=5000, ntries=3, gradtol=1e-14), exactly what
MCPCA_decompose(T, r) and the paper notebooks themselves use. An
earlier version of this script used a reduced maxiter=300, ntries=1
budget (preserved as pkr_grid_results_maxiter300.csv) to keep the
216-run grid affordable; measured directly, that reduced budget only
under-times t_svd by ~1.1-1.6x on these near-exact-rank synthetic
tensors (gradtol triggers early exit well before 300 iterations in
most configs) -- much less than the naive 5000/300 ratio would
suggest, and NNLS is unaffected (maxiter/ntries are spm_21sym-only).

Grid: p in {60, 120, 180}, r/p ratio in {0.05, 0.10, 0.20, 1/3}, so
r = p * num // den is always an exact integer. Each ratio gets its OWN
target list (rather than one shared list) because different ratios need
different p*r base units to divide evenly -- see the RATIO_TARGETS table
below, precomputed so every (p, ratio, target) combination gives an
integer k with p*r*k exactly equal to the target.

No target/shape is capped for cost: some corners (large p, large r,
i.e. ratio=1/3 at p=180) are known to be slow -- one point measured
313s alone -- but that's fine, this is meant to run to completion
however long it takes.

Robustness: results are written to the CSV incrementally (flushed after
every single run, not batched at the end), and a run already present in
the CSV is skipped on restart -- so an interrupted run loses nothing
and can just be re-launched to pick up where it left off.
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

# True spm_21sym defaults (maxiter=5000, ntries=3, gradtol=1e-14) --
# see module docstring. Not passed explicitly; spm_21sym(T, r) below
# uses its own defaults, exactly matching MCPCA_decompose(T, r).
NOISE_REL = 1e-4
N_REPEATS = 3

P_VALUES = [60, 120, 180]

# (numerator, denominator, label) -- r = p*num//den, always exact for
# every p in P_VALUES.
RATIOS = [(1, 20, "0.05"), (1, 10, "0.10"), (1, 5, "0.20"), (1, 3, "0.333")]

# Precomputed per-ratio exact target lists (see module docstring). Each
# value is a multiple of that ratio's LCM of p*r across all three p, so
# every (p, ratio, target) combination divides evenly.
RATIO_TARGETS = {
    "0.05":  [32400, 97200, 298080, 997920, 3000240, 9998640],
    "0.10":  [25920, 103680, 298080, 997920, 2993760, 10005120],
    "0.20":  [25920, 103680, 311040, 1010880, 3006720, 10005120],
    "0.333": [43200, 86400, 302400, 993600, 2980800, 9979200],
}

OUT_PATH = os.path.join(os.path.dirname(__file__), "pkr_grid_results.csv")
FIELDNAMES = ["p", "r", "ratio", "k", "pkr", "target", "rep",
              "t_svd", "t_nnls", "t_total", "rel_error", "seed"]


def all_configs():
    for num, den, label in RATIOS:
        for target in RATIO_TARGETS[label]:
            for p in P_VALUES:
                r = p * num // den
                assert target % (p * r) == 0, (p, r, target)
                k = target // (p * r)
                pkr = p * r * k
                assert pkr == target
                for rep in range(N_REPEATS):
                    yield dict(p=p, r=r, ratio=label, k=k, pkr=pkr, target=target, rep=rep)


def make_tensor(p, k, r, rng, noise_rel=NOISE_REL):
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
    """Set of (p, r, ratio, target, rep) already present in the CSV."""
    done = set()
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, newline="") as f:
            for row in csv.DictReader(f):
                done.add((int(row["p"]), int(row["r"]), row["ratio"],
                           int(row["target"]), int(row["rep"])))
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
    n_run = n_skip = 0
    for cfg in all_configs():
        key = (cfg["p"], cfg["r"], cfg["ratio"], cfg["target"], cfg["rep"])
        seed = seed_counter
        seed_counter += 1
        if key in done:
            n_skip += 1
            continue

        p, r, k, target = cfg["p"], cfg["r"], cfg["k"], cfg["target"]
        rng = np.random.default_rng(seed)
        T = make_tensor(p, k, r, rng)
        A, B, t_svd, t_nnls = decompose_timed(T, r)
        err = relative_error(T, A, B)

        row = dict(cfg, t_svd=t_svd, t_nnls=t_nnls, t_total=t_svd + t_nnls,
                   rel_error=err, seed=seed)
        writer.writerow(row)
        f.flush()
        n_run += 1

        print(f"p={p:4d} r={r:3d} ratio={cfg['ratio']:>6s} k={k:6d} "
              f"target={target:>10d} rep={cfg['rep']}  "
              f"t_svd={t_svd:8.3f}s  t_nnls={t_nnls:8.3f}s  "
              f"total={t_svd+t_nnls:8.3f}s  rel_err={err:.2e}", flush=True)

    f.close()
    print(f"Done. Ran {n_run} new, skipped {n_skip} already-completed. -> {OUT_PATH}")


if __name__ == "__main__":
    main()
