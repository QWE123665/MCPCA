#!/usr/bin/env python3
"""
Orthogonal A, sample complexity (Supplementary Figure S2C): the input tensors.

One fixed ground truth (seed 1): p=100, k=50, r=60, A with QR-orthogonalized
columns, sparse non-negative B (generate_ground_truth_fig2b_v2). For each of
the 18 per-context sample sizes in N_LIST (10 to 83,768, about four per
decade) it draws N Gaussian samples per context and saves the sample
covariance tensor to data/trials/trial_N<idx>.mat (T, T_exact, A_true, N),
idx = 0-17. T_exact is the noiseless covariance tensor; run_python_methods.py
redraws raw samples from it for the stacked-data SVD baseline.

Resumable: existing files are skipped, with the random stream advanced as if
they had been drawn.

    python generate_trials.py
"""
import os
import sys

import numpy as np
from scipy.io import savemat

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "methods"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "src"))
from benchmark_algorithm_comparison import generate_ground_truth_fig2b_v2  # noqa: E402

P, K, R = 100, 50, 60
SEED = 1
N_LIST = np.array([10, 18, 32, 56, 100, 143, 242, 412, 702, 1194, 2031, 3455,
                   5878, 10000, 17013, 28943, 49239, 83768])
TRIALS_DIR = os.path.join(HERE, "data", "trials")


def main():
    os.makedirs(TRIALS_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    A, _, T_exact, density, n_tries = generate_ground_truth_fig2b_v2(P, K, R, rng, orthogonal=True)
    print(f"ground truth: B density {density:.3f} ({n_tries} draws)", flush=True)
    np.save(os.path.join(TRIALS_DIR, "A_true.npy"), A)
    np.save(os.path.join(TRIALS_DIR, "N_list.npy"), N_LIST)

    sqrt_T = []
    for i in range(K):
        w, V = np.linalg.eigh(T_exact[:, :, i])
        sqrt_T.append(V @ np.diag(np.sqrt(np.clip(w, 0, None))) @ V.T)

    for idx, N in enumerate(N_LIST):
        out_path = os.path.join(TRIALS_DIR, f"trial_N{idx}.mat")
        skip = os.path.exists(out_path)
        T = np.empty_like(T_exact)
        for i in range(K):
            X = rng.standard_normal((N, P)) @ sqrt_T[i].T
            if not skip:
                T[:, :, i] = np.cov(X, rowvar=False)
        if not skip:
            savemat(out_path, {"T": T, "T_exact": T_exact, "A_true": A, "N": N})
            print(f"idx {idx} (N={N}) saved", flush=True)


if __name__ == "__main__":
    main()
