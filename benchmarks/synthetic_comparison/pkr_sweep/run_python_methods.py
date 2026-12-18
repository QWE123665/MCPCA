#!/usr/bin/env python3
"""
p, k, r sweep, Python side: one (sweep, value) point per call.

Baseline p=100, k=50, r=60; one dimension varies at a time:
  p in 60..400   (k=50, r=60)      10 points
  k in 10..800   (p=100, r=60)     11 points
  r in 10..100   (p=100, k=50)     12 points
40 trials per point. Each trial draws a non-orthogonal A (unit-norm Gaussian
columns) and a sparse non-negative B with no empty or collinear columns
(generate_ground_truth_fig2b_v2), then replaces each context's covariance by
the sample covariance of N=1000 Gaussian draws. Fits the nine Python methods
at the true r and scores each by Ascore against the true A.

Writes to <out_dir> (default results/raw):
  results_<sweep>_<value>.csv   sweep, value, method, trial, time, ascore
  tensors_<sweep>_<value>.mat   T and A_true of all 40 trials, read by
                                run_matlab_methods.m (up to ~1.3 GB per point)
Resumable: (method, trial) rows already in the CSV are skipped, and an
existing tensors file is loaded instead of redrawn.

    python run_python_methods.py <task 0-32> [out_dir]
    (on the cluster: sbatch submit_python.sbatch, one array task per point)
"""
import csv
import os
import sys
import time

import numpy as np
from scipy.io import savemat, loadmat

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "methods"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
from benchmark_algorithm_comparison import (  # noqa: E402
    generate_ground_truth_fig2b_v2, add_noise_finite_sample,
    run_mspm, run_jennrich, run_pca_svd, run_hogsvd, run_ffdiag_nonortho,
    run_qrj1d, run_pca_stack, run_pca_c,
)
from mcpca.MCPCA_core import similarity_measures  # noqa: E402

N_TRIALS = 40
N_SAMPLES = 1000
BASELINE = dict(p=100, k=50, r=60)
SWEEPS = {
    "p": (60, 80, 100, 125, 150, 200, 250, 300, 350, 400),
    "k": (10, 20, 35, 50, 75, 100, 150, 200, 300, 400, 800),
    "r": (10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100),
}
ALL_POINTS = [(sweep, v) for sweep in ("p", "k", "r") for v in SWEEPS[sweep]]   # task id -> point

# One rng (seed 1) per point draws the ground truth of every trial; Jennrich and
# PCA-C draw from it too, so the order matters.
METHODS = {
    "MCPCA":           lambda T, r, rng: run_mspm(T, r),
    "Jennrich":        lambda T, r, rng: run_jennrich(T, r, rng),
    "PCA/SVD":         lambda T, r, rng: run_pca_svd(T, r),
    "HOGSVD":          lambda T, r, rng: run_hogsvd(T, r),
    "FFDIAG-nonortho": lambda T, r, rng: run_ffdiag_nonortho(T, r),
    "QRJ1D":           lambda T, r, rng: run_qrj1d(T, r),
    "PCA-STACK":       lambda T, r, rng: run_pca_stack(T, r),
    "PCA-C":           lambda T, r, rng: run_pca_c(T, r, rng),
}
FIELDNAMES = ["sweep", "value", "method", "trial", "time", "ascore"]


def main():
    task = int(sys.argv[1])
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "results", "raw")
    os.makedirs(out_dir, exist_ok=True)
    sweep, value = ALL_POINTS[task]
    dims = {**BASELINE, sweep: value}
    p, k, r = dims["p"], dims["k"], dims["r"]
    print(f"task {task}: {sweep}={value} -> p={p}, k={k}, r={r}", flush=True)

    csv_path = os.path.join(out_dir, f"results_{sweep}_{value}.csv")
    mat_path = os.path.join(out_dir, f"tensors_{sweep}_{value}.mat")
    done = set()
    if os.path.exists(csv_path):
        with open(csv_path, newline="") as f:
            done = {(row["method"], int(row["trial"])) for row in csv.DictReader(f)}

    cached = os.path.exists(mat_path)
    if cached:
        d = loadmat(mat_path)
        all_T, all_A = d["T"], d["A_true"]
    else:
        all_T = np.empty((N_TRIALS, p, p, k), dtype=np.float32)
        all_A = np.empty((N_TRIALS, p, r), dtype=np.float32)

    rng = np.random.default_rng(1)
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if not done:
            writer.writeheader()
        for trial in range(N_TRIALS):
            if cached:
                T, A_true = all_T[trial], all_A[trial]
            else:
                A_true, _, T_exact, _, _ = generate_ground_truth_fig2b_v2(p, k, r, rng)
                T = add_noise_finite_sample(T_exact, N_SAMPLES, rng)
                all_T[trial], all_A[trial] = T, A_true
            for name, fit in METHODS.items():
                if (name, trial) in done:
                    continue
                t0 = time.perf_counter()
                A_hat, _ = fit(T, r, rng)
                elapsed = time.perf_counter() - t0
                writer.writerow(dict(sweep=sweep, value=value, method=name, trial=trial, time=elapsed,
                                     ascore=similarity_measures(A_true, A_hat)[0]))
                f.flush()
                print(f"  trial {trial} {name}: {elapsed:.2f}s", flush=True)

    if not cached:
        savemat(mat_path, {"T": all_T, "A_true": all_A, "p": p, "k": k, "r": r})
        print(f"saved {mat_path}", flush=True)


if __name__ == "__main__":
    main()
