#!/usr/bin/env python3
"""
Orthogonal A, sample complexity (Supplementary Figure S2C), Python side.

For one sample-size index, fits the nine Python methods at r=60 to
data/trials/trial_N<idx>.mat, 20 repeats each, and records runtime and
Ascore. The repeats share the tensor and differ only in each method's own
randomness. The stacked-data SVD needs raw samples rather than the
covariance tensor: one set of N samples per context is redrawn from the
noiseless tensor T_exact and reused across repeats.

Writes results/raw/python_results_N<idx>.csv (N_idx, N, method, rep, time,
ascore). Resumable: (method, rep) pairs already in that file are skipped.

    python run_python_methods.py <N_idx 0-17>
    (on the cluster: sbatch submit_python.sbatch, one array task per N)
"""
import csv
import os
import sys
import time

import numpy as np
from scipy.io import loadmat

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "methods"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "src"))
from benchmark_algorithm_comparison import (  # noqa: E402
    draw_finite_sample_data,
    run_mspm, run_ffdiag_ortho, run_jennrich, run_hogsvd, run_svd_stacked,
    run_pca_stack, run_pca_c, run_pca_svd, run_jacobi,
)
from mcpca.MCPCA_core import similarity_measures  # noqa: E402

R = 60
N_REPS = 20
TRIALS_DIR = os.path.join(HERE, "data", "trials")
RAW_DIR = os.path.join(HERE, "results", "raw")
FIELDNAMES = ["N_idx", "N", "method", "rep", "time", "ascore"]

# The order matters: Jennrich and PCA-C draw from the shared rng.
METHODS = {
    "MCPCA":     lambda T, rng, X: run_mspm(T, R)[0],
    "FFDIAG":    lambda T, rng, X: run_ffdiag_ortho(T, R)[0],
    "Jennrich":  lambda T, rng, X: run_jennrich(T, R, rng)[0],
    "HOGSVD":    lambda T, rng, X: run_hogsvd(T, R)[0],
    "SVD":       lambda T, rng, X: run_svd_stacked(X, R),
    "PCA-STACK": lambda T, rng, X: run_pca_stack(T, R)[0],
    "PCA-C":     lambda T, rng, X: run_pca_c(T, R, rng)[0],
    "PCA-SVD":   lambda T, rng, X: run_pca_svd(T, R)[0],
    "Jacobi":    lambda T, rng, X: run_jacobi(T, R)[0],
}


def main():
    idx = int(sys.argv[1])
    os.makedirs(RAW_DIR, exist_ok=True)
    out_path = os.path.join(RAW_DIR, f"python_results_N{idx}.csv")

    mat = loadmat(os.path.join(TRIALS_DIR, f"trial_N{idx}.mat"))
    T, T_exact, A_true, N = mat["T"], mat["T_exact"], mat["A_true"], int(mat["N"].squeeze())

    done = set()
    if os.path.exists(out_path):
        with open(out_path, newline="") as f:
            done = {(row["method"], int(row["rep"])) for row in csv.DictReader(f)}

    rng = np.random.default_rng(1000 + idx)
    _, X_list = draw_finite_sample_data(T_exact, N, rng)

    new = not os.path.exists(out_path)
    with open(out_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if new:
            writer.writeheader()
        for method, fit in METHODS.items():
            for rep in range(N_REPS):
                if (method, rep) in done:
                    continue
                t0 = time.perf_counter()
                A_hat = fit(T, rng, X_list)
                elapsed = time.perf_counter() - t0
                writer.writerow(dict(N_idx=idx, N=N, method=method, rep=rep, time=elapsed,
                                     ascore=similarity_measures(A_true, A_hat)[0]))
                f.flush()
            print(f"N_idx={idx} (N={N}) {method} done", flush=True)


if __name__ == "__main__":
    main()
