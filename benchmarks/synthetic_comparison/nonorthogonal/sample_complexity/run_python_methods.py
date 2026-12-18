#!/usr/bin/env python3
"""
Sample complexity, Python side: MCPCA, ALS, Jennrich, PCA-SVD, HOGSVD, FFDIAG,
QRJ1D, PCA-STACK and PCA-C on ONE of the 18 sample sizes (one SLURM array
task), 20 repeats each, rank r=60. Scores each fit by Ascore against the true A.

Repeats vary only each algorithm's own randomness on the fixed T of that
sample size. PCA-SVD, HOGSVD, FFDIAG, QRJ1D and PCA-STACK are deterministic,
so their repeats are identical; they are still run 20 times so every method
has the same n.
Every call is seeded with seed(N_idx, method, rep), the same seed scheme
run_matlab_methods.m uses, so reruns give identical fits.

Appends to <out_dir>/python_N<idx>.csv (N_idx, N, method, rep, time, ascore);
resumable, skips (method, rep) rows already written.

    python run_python_methods.py <N_idx 0-17> [--out-dir results/raw] [--reps 20]
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
from scipy.io import loadmat

HERE = os.path.dirname(os.path.abspath(__file__))
BENCHMARKS = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(BENCHMARKS, "methods"))
sys.path.insert(0, os.path.join(BENCHMARKS, "..", "src"))
sys.path.insert(0, os.path.join(HERE, ".."))
from generate_trials import trial_path  # noqa: E402
from benchmark_algorithm_comparison import (  # noqa: E402
    run_mspm, run_als, run_jennrich, run_pca_svd, run_hogsvd,
    run_ffdiag_nonortho, run_qrj1d, run_pca_stack, run_pca_c,
)
from mcpca.MCPCA_core import similarity_measures  # noqa: E402

R = 60
# Position in ALL_METHODS sets the method's seed; run_matlab_methods.m uses the same list.
ALL_METHODS = ["MCPCA", "ALS", "Jennrich", "PCA/SVD", "HOGSVD", "FFDIAG-nonortho", "QRJ1D",
               "PCA-STACK", "PCA-C",
               "tensorlab_nls", "tensorlab_minf", "tensorlab_nls_svdinit", "tensorlab_nls_jennrichinit"]
METHODS = {
    "MCPCA":           lambda T, s: run_mspm(T, R, random_state=s),
    "ALS":             lambda T, s: run_als(T, R, np.random.default_rng(s), n_iter_max=20),
    "Jennrich":        lambda T, s: run_jennrich(T, R, np.random.default_rng(s)),
    "PCA/SVD":         lambda T, s: run_pca_svd(T, R),
    "HOGSVD":          lambda T, s: run_hogsvd(T, R),
    "FFDIAG-nonortho": lambda T, s: run_ffdiag_nonortho(T, R),
    "QRJ1D":           lambda T, s: run_qrj1d(T, R),
    "PCA-STACK":       lambda T, s: run_pca_stack(T, R),
    "PCA-C":           lambda T, s: run_pca_c(T, R, np.random.default_rng(s)),
}
FIELDS = ["N_idx", "N", "method", "rep", "time", "ascore"]


def seed(idx, method, rep):
    return 10000 * idx + 100 * ALL_METHODS.index(method) + rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("N_idx", type=int)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "results", "raw"))
    ap.add_argument("--reps", type=int, default=20)
    args = ap.parse_args()
    idx = args.N_idx

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"python_N{idx}.csv")
    done = set()
    if os.path.exists(out_path):
        with open(out_path, newline="") as f:
            done = {(r["method"], int(r["rep"])) for r in csv.DictReader(f)}

    mat = loadmat(trial_path(idx))
    T, A_true, N = mat["T"], mat["A_true"], int(mat["N"].squeeze())

    new = not os.path.exists(out_path)
    with open(out_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        for method, fit in METHODS.items():
            for rep in range(args.reps):
                if (method, rep) in done:
                    continue
                t0 = time.perf_counter()
                A_hat, _ = fit(T, seed(idx, method, rep))
                elapsed = time.perf_counter() - t0
                writer.writerow(dict(N_idx=idx, N=N, method=method, rep=rep, time=elapsed,
                                     ascore=similarity_measures(A_true, A_hat)[0]))
                f.flush()
            print(f"N_idx={idx} {method} done", flush=True)


if __name__ == "__main__":
    main()
