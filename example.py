"""Rank selection and decomposition on simulated data with a known rank.

Simulates k contexts whose covariances share r_true directions, runs the robustness-based rank
selection (opens the interactive page in a browser), then decomposes at the true rank.

usage: python example.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))

import numpy as np

import mcpca

rng = np.random.default_rng(0)
p, k, r_true, n = 30, 6, 4, 2000

A_true = rng.standard_normal((p, r_true))
A_true /= np.linalg.norm(A_true, axis=0)
B_true = rng.uniform(0.5, 3.0, size=(k, r_true))
X_list = [rng.multivariate_normal(np.zeros(p), A_true @ np.diag(B_true[i]) @ A_true.T + 0.05 * np.eye(p), size=n)
          for i in range(k)]
T = mcpca.cov_tensor(X_list)

# Rank selection: bootstrap resamples samples within each context.
raw_data = np.vstack(X_list)
raw_groups = np.repeat(np.arange(k), n)
results = mcpca.run_rank_selection(T, 1, 10, seeds=10, boot=10, gap=2,
                                   raw_data=raw_data, raw_groups=raw_groups, html=True, verbose=False)

for r, score in mcpca.robustness_scores(results, threshold=0.9).items():
    print(f"rank {r}: robustness score {score:.3f}")


model = mcpca.MCPCA(n_components=r_true, random_state=0).fit(X_list)
A1, B1 = model.components_, model.loadings_
print('Ascore against the true directions:', mcpca.similarity_measures(A_true, A1)[0])


A2, B2 = mcpca.fit_tensor(T, r_true, random_state=0)
print('Ascore against the true directions:', mcpca.similarity_measures(A_true, A2)[0])