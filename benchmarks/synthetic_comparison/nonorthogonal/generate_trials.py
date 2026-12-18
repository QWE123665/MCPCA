#!/usr/bin/env python3
"""
Ground truth and sample covariance tensors for the non-orthogonal
sample-complexity and reconstruction-error experiments.

One fixed ground truth (seed 1): p=100 features, k=50 contexts, r=60
components. A has N(0,1) entries and unit-norm columns (not orthogonalised);
B is k x r sparse non-negative, each entry active with probability 0.2 with
value |N(0,1)|. Context i has covariance A diag(B_i) A^T.

Only the number of samples per context N varies: 18 values, N_LIST, from 10
to 83,768, about four per decade evenly spaced on a log axis. For sample size
idx, N samples are drawn per context (seeded with (1, idx)) and T[:, :, i] is
their sample covariance.

Writes data/trials/trial_N<idx>.mat (T, A_true, N) for idx = 0..17, read by
both the Python and the MATLAB runners. Resumable: existing files are kept.

    python generate_trials.py       # ~70 MB
"""
import os

import numpy as np
from scipy.io import savemat

HERE = os.path.dirname(os.path.abspath(__file__))
TRIALS_DIR = os.path.join(HERE, "data", "trials")

P, K, R = 100, 50, 60
B_DENSITY = 0.2
SEED = 1
N_LIST = [10, 18, 32, 56, 100, 143, 242, 412, 702, 1194, 2031, 3455, 5878, 10000, 17013, 28943, 49239, 83768]


def ground_truth():
    """A (P x R), B (K x R) and the population covariance tensor (P x P x K)."""
    rng = np.random.default_rng(SEED)
    A = rng.standard_normal((P, R))
    A /= np.linalg.norm(A, axis=0, keepdims=True)
    mask = rng.random((K, R)) < B_DENSITY
    B = mask * np.abs(rng.standard_normal((K, R)))
    return A, B, np.einsum("np,kp,mp->nmk", A, B, A)


def population_tensor():
    return ground_truth()[2]


def trial_path(idx):
    return os.path.join(TRIALS_DIR, f"trial_N{idx}.mat")


def main():
    os.makedirs(TRIALS_DIR, exist_ok=True)
    A, _, cov = ground_truth()
    sqrt_cov = []
    for i in range(K):
        w, V = np.linalg.eigh(cov[:, :, i])
        sqrt_cov.append(V @ np.diag(np.sqrt(np.clip(w, 0, None))) @ V.T)

    for idx, N in enumerate(N_LIST):
        if os.path.exists(trial_path(idx)):
            continue
        rng = np.random.default_rng([SEED, idx])
        T = np.empty_like(cov)
        for i in range(K):
            X = rng.standard_normal((N, P)) @ sqrt_cov[i].T
            T[:, :, i] = np.cov(X, rowvar=False)
        savemat(trial_path(idx), {"T": T, "A_true": A, "N": N})
        print(f"idx {idx} (N={N}) saved", flush=True)


if __name__ == "__main__":
    main()
