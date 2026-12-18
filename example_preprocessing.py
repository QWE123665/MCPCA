"""PCA preprocessing workflow on simulated high-dimensional data with a known rank.

Simulates k contexts with many features whose covariances share r_true directions, then:
  1. reduces all contexts to one shared PCA space (pca_reduce),
  2. chooses the rank in that space (run_rank_selection, robustness_scores),
  3. fits MCPCA with the PCA attached: original features in, components in the original features out,
  4. computes each sample's scores on the components,
  5. saves the PCA basis.

usage: python example_preprocessing.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))

import numpy as np

import mcpca

rng = np.random.default_rng(0)
n_features, k, r_true, n = 2000, 6, 4, 1500

A_true = rng.standard_normal((n_features, r_true))
A_true /= np.linalg.norm(A_true, axis=0)
B_true = rng.uniform(0.5, 3.0, size=(k, r_true))
X_list = []
for i in range(k):
    signal = rng.standard_normal((n, r_true)) * np.sqrt(B_true[i]) @ A_true.T
    noise = 0.05 * rng.standard_normal((n, n_features))
    X_list.append(signal + noise + 0.02 * rng.standard_normal(n_features))   # context-specific mean

# 1. One PCA on all contexts' samples; each context's samples in the shared PC space.
pre = mcpca.pca_reduce(X_list, n_components=50, random_state=0)
print(f"PCA: {pre.n_features} features -> {pre.n_pcs} PCs, "
      f"explaining {pre.explained_variance_ratio.sum():.1%} of the variance")

# 2. Rank selection in PC space; the bootstrap resamples samples within each context.
T = mcpca.cov_tensor(pre.scores)
results = mcpca.run_rank_selection(T, 1, 8, seeds=5, boot=5, gap=2,
                                   raw_data=np.vstack(pre.scores),
                                   raw_groups=np.repeat(np.arange(k), [len(Z) for Z in pre.scores]),
                                   verbose=False)
for r, score in mcpca.robustness_scores(results, threshold=0.9).items():
    print(f"rank {r}: robustness score {score:.3f}")

# 3. Fit on the original features with the PCA attached, at the chosen rank.
model = mcpca.MCPCA(n_components=r_true, pca=pre, random_state=0, verbose=False).fit(X_list)
print('components:', model.components_.shape,
      '| Ascore against the true directions:', mcpca.similarity_measures(A_true, model.components_)[0])

# 4. Per-sample scores on the r components, from the original features.
Z_list = model.transform(X_list)                         # one (n_i, r) array per context
print('scores per sample:', [Z.shape for Z in Z_list])

# 5. Keep the PCA basis; loading it gives the same mapping back to the features.
with tempfile.TemporaryDirectory() as tmp:
    pre.save(Path(tmp) / 'pca_basis.npz')
    basis = mcpca.PCAReduction.load(Path(tmp) / 'pca_basis.npz')
    print('reloaded basis maps the components identically:',
          np.array_equal(basis.to_features(model.components_pc_), model.components_))
