#!/usr/bin/env python3
"""
Generates the 50 ground-truth trials for the rank-misspecification sweep:
p=100, k=50, r_true=30; A with N(0,1) entries and unit-norm columns; sparse
non-negative B (each entry active with probability 0.5, value |N(0,1)|);
each context's tensor slice is the sample covariance of N=1000 Gaussian
draws from A diag(B_i) A^T.

Writes one .mat per trial to data/trials/trial_<i>.mat with T (p,p,k),
A_true (p,r_true) and B_true (k,r_true), so the Python and MATLAB runs score
identical tensors. Resumable; seeded, so reruns give the same trials.

    python generate_trials.py
"""
import os
import numpy as np
from scipy.io import savemat

HERE = os.path.dirname(os.path.abspath(__file__))
TRIALS_DIR = os.path.join(HERE, "data", "trials")

P, K, R_TRUE = 100, 50, 30
B_DENSITY = 0.5
N_SAMPLES = 1000
N_TRIALS = 50
SEED = 1


def generate_ground_truth(p, k, r, rng, b_density=0.5):
    A = rng.standard_normal((p, r))
    A /= np.linalg.norm(A, axis=0, keepdims=True)
    mask = rng.random((k, r)) < b_density
    B = mask * np.abs(rng.standard_normal((k, r)))
    T = np.einsum("np,kp,mp->nmk", A, B, A)
    return A, B, T


def add_noise_finite_sample(T, N, rng):
    n, _, k = T.shape
    T_noisy = np.empty_like(T)
    for i in range(k):
        eigval, eigvec = np.linalg.eigh(T[:, :, i])
        eigval = np.clip(eigval, 0, None)
        sqrt_Ti = eigvec @ np.diag(np.sqrt(eigval)) @ eigvec.T
        X = rng.standard_normal((N, n)) @ sqrt_Ti.T
        T_noisy[:, :, i] = np.cov(X, rowvar=False)
    return T_noisy


def main():
    os.makedirs(TRIALS_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    for trial in range(N_TRIALS):
        out_path = os.path.join(TRIALS_DIR, f"trial_{trial}.mat")
        if os.path.exists(out_path):
            # advance rng identically whether or not we skip, so later
            # trials are reproducible regardless of partial reruns
            A_true, B_true, T_exact = generate_ground_truth(P, K, R_TRUE, rng, B_DENSITY)
            add_noise_finite_sample(T_exact, N_SAMPLES, rng)
            continue
        A_true, B_true, T_exact = generate_ground_truth(P, K, R_TRUE, rng, B_DENSITY)
        T_noisy = add_noise_finite_sample(T_exact, N_SAMPLES, rng)
        savemat(out_path, {"T": T_noisy, "A_true": A_true, "B_true": B_true})
        print(f"trial {trial} saved", flush=True)
    print("done")


if __name__ == "__main__":
    main()
