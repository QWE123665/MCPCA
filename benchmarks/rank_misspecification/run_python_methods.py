#!/usr/bin/env python3
"""
MCPCA (method key "MSPM"), ALS, Jennrich and PCA/SVD on every trial in
data/trials/ at r_fit = 20, 22, ..., 40. Each fit is scored with the
non-exclusive Ascore (each true component's best |cosine| among the fitted
columns), since r_fit < r_true leaves too few columns for a one-to-one match.
Every fit is seeded with fit_seed(trial, r_fit) = 100 * trial + r_fit (the
same seed run_nls.m uses for NLS), so reruns, including resumed ones, give
identical scores. Resumable: appends to results/python_methods_results.csv,
skipping (method, r_fit, trial) rows already present.

    python run_python_methods.py
"""
import csv
import os
import sys
import time

import numpy as np
from scipy.io import loadmat

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "methods"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from benchmark_algorithm_comparison import run_mspm, run_als, run_jennrich, run_pca_svd  # noqa: E402
from mcpca.MCPCA_core import similarity_measures  # noqa: E402

TRIALS_DIR = os.path.join(HERE, "data", "trials")
OUT_PATH = os.path.join(HERE, "results", "python_methods_results.csv")
R_FITS = list(range(20, 41, 2))
N_TRIALS = 50
METHODS = ["MSPM", "ALS", "Jennrich", "PCA/SVD"]
FIELDNAMES = ["value", "method", "trial", "time", "ascore"]


def fit_seed(trial, r_fit):
    return 100 * trial + r_fit


def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                done.add((row["method"], int(row["value"]), int(row["trial"])))
    return done


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    done = load_done(OUT_PATH)
    write_header = not os.path.exists(OUT_PATH)
    f = open(OUT_PATH, "a", newline="")
    writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
    if write_header:
        writer.writeheader()

    for trial in range(N_TRIALS):
        mat = loadmat(os.path.join(TRIALS_DIR, f"trial_{trial}.mat"))
        T, A_true = mat["T"], mat["A_true"]
        for r_fit in R_FITS:
            for method in METHODS:
                if (method, r_fit, trial) in done:
                    continue
                seed = fit_seed(trial, r_fit)
                rng = np.random.default_rng(seed)
                t0 = time.perf_counter()
                if method == "MSPM":
                    A_hat, _ = run_mspm(T, r_fit, random_state=seed)
                elif method == "ALS":
                    A_hat, _ = run_als(T, r_fit, rng, n_iter_max=20)
                elif method == "Jennrich":
                    A_hat, _ = run_jennrich(T, r_fit, rng)
                elif method == "PCA/SVD":
                    A_hat, _ = run_pca_svd(T, r_fit)
                else:
                    raise ValueError(method)
                elapsed = time.perf_counter() - t0
                writer.writerow(dict(
                    value=r_fit, method=method, trial=trial, time=elapsed,
                    ascore=similarity_measures(A_true, A_hat, matching="nonexclusive")[0]))
                f.flush()
        print(f"trial {trial} done", flush=True)
    f.close()
    print("DONE_PYTHON_METHODS")


if __name__ == "__main__":
    main()
