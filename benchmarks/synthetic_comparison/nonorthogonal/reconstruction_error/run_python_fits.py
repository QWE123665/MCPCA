#!/usr/bin/env python3
"""
Reconstruction error, Python side: fits MCPCA (rank 60) 20 times on ONE of
the 18 sample sizes and saves every fit's A and B to
<out_dir>/fits_MCPCA_N<idx>.npz (As: reps x p x r, Bs: reps x k x r).
Repeat `rep` is seeded with 10000*idx + rep. Skips sizes already saved.

    python run_python_fits.py <N_idx 0-17> [--out-dir results/fits]
"""
import argparse
import os
import sys

import numpy as np
from scipy.io import loadmat

HERE = os.path.dirname(os.path.abspath(__file__))
BENCHMARKS = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(BENCHMARKS, "methods"))
sys.path.insert(0, os.path.join(BENCHMARKS, "..", "src"))
sys.path.insert(0, os.path.join(HERE, ".."))
from benchmark_algorithm_comparison import run_mspm  # noqa: E402
from generate_trials import trial_path  # noqa: E402

R, N_REPS = 60, 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("N_idx", type=int)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "results", "fits"))
    args = ap.parse_args()
    idx = args.N_idx
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"fits_MCPCA_N{idx}.npz")
    if os.path.exists(path):
        print("exists:", path)
        return
    T = loadmat(trial_path(idx))["T"]
    fits = [run_mspm(T, R, random_state=10000 * idx + rep) for rep in range(N_REPS)]
    np.savez(path, As=np.array([A for A, _ in fits]), Bs=np.array([B for _, B in fits]))
    print("saved", path)


if __name__ == "__main__":
    main()
