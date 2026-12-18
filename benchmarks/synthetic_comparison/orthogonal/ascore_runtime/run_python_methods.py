#!/usr/bin/env python3
"""
Orthogonal A, Ascore vs runtime (Supplementary Figure S2B), Python side.

One trial per call: draws a fresh ground truth (p=100, k=50, r=60, A with
QR-orthogonalized columns, sparse non-negative B) with seed 1000 + trial,
takes the per-context sample covariances of N=1000 Gaussian draws, saves
the tensor to data/trials/tensor_trial<trial>.mat for run_matlab_methods.m,
then fits the nine Python methods at r=60 and records runtime and Ascore.

Writes results/raw/results_trial<trial>.csv (method, trial, time, ascore,
log_recon_error). Resumable: methods already in that file are skipped.

    python run_python_methods.py <trial 0-39>
    (on the cluster: sbatch submit_python.sbatch, one array task per trial)
"""
import csv
import os
import sys
import time

import numpy as np
from scipy.io import savemat

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "methods"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "src"))
from benchmark_algorithm_comparison import (  # noqa: E402
    generate_ground_truth_fig2b_v2, draw_finite_sample_data,
    run_mspm, run_jacobi, run_ffdiag_ortho, run_jennrich, run_hogsvd,
    run_svd_stacked, run_pca_stack, run_pca_c, run_pca_svd,
)
from mcpca.MCPCA_core import similarity_measures  # noqa: E402

P, K, R = 100, 50, 60
N_SAMPLES = 1000
TRIALS_DIR = os.path.join(HERE, "data", "trials")
RAW_DIR = os.path.join(HERE, "results", "raw")
FIELDNAMES = ["method", "trial", "time", "ascore", "log_recon_error"]

# The order matters: Jennrich and PCA-C draw from the trial's rng.
METHODS = {
    "MCPCA":     lambda T, rng, X: run_mspm(T, R),
    "Jacobi":    lambda T, rng, X: run_jacobi(T, R),
    "FFDIAG":    lambda T, rng, X: run_ffdiag_ortho(T, R),
    "Jennrich":  lambda T, rng, X: run_jennrich(T, R, rng),
    "HOGSVD":    lambda T, rng, X: run_hogsvd(T, R),
    "SVD":       lambda T, rng, X: (run_svd_stacked(X, R), None),
    "PCA-STACK": lambda T, rng, X: run_pca_stack(T, R),
    "PCA-C":     lambda T, rng, X: run_pca_c(T, R, rng),
    "PCA-SVD":   lambda T, rng, X: run_pca_svd(T, R),
}


def main():
    trial = int(sys.argv[1])
    os.makedirs(TRIALS_DIR, exist_ok=True)
    os.makedirs(RAW_DIR, exist_ok=True)
    csv_path = os.path.join(RAW_DIR, f"results_trial{trial}.csv")
    mat_path = os.path.join(TRIALS_DIR, f"tensor_trial{trial}.mat")

    done = set()
    if os.path.exists(csv_path):
        with open(csv_path, newline="") as f:
            done = {row["method"] for row in csv.DictReader(f)}

    rng = np.random.default_rng(1000 + trial)
    A_true, _, T_exact, density, n_tries = generate_ground_truth_fig2b_v2(P, K, R, rng, orthogonal=True)
    T, X_list = draw_finite_sample_data(T_exact, N_SAMPLES, rng)
    print(f"trial {trial}: B density {density:.3f} ({n_tries} draws)", flush=True)
    if not os.path.exists(mat_path):
        savemat(mat_path, {"T": T.astype(np.float32), "A_true": A_true.astype(np.float32),
                           "r": R, "p": P, "k": K, "trial": trial})

    def log_recon_error(A_hat, B_hat):
        if B_hat is None:
            return float("nan")
        T_hat = np.einsum("np,kp,mp->nmk", A_hat, B_hat, A_hat)
        return float(np.log10(np.linalg.norm(T_exact - T_hat) / np.linalg.norm(T_exact)))

    new = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if new:
            writer.writeheader()
        for name, fit in METHODS.items():
            if name in done:
                continue
            t0 = time.perf_counter()
            A_hat, B_hat = fit(T, rng, X_list)
            elapsed = time.perf_counter() - t0
            writer.writerow({"method": name, "trial": trial, "time": elapsed,
                             "ascore": similarity_measures(A_true, A_hat)[0],
                             "log_recon_error": log_recon_error(A_hat, B_hat)})
            f.flush()
            print(f"  {name}: {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
