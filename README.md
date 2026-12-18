# MCPCA (Multi-Context Principal Component Analysis)

This repository implements **Multi-Context Principal Component Analysis (MCPCA)**, a method for analyzing multiple datasets (“contexts”) that share the same features. MCPCA decomposes context-dependent covariance structure into components that are shared across subsets of contexts.


## Installation

Install from PyPI (Python >= 3.10):

```bash
pip install mcpca
```

This installs mcpca together with numpy, scipy, matplotlib and scikit-learn. Add the `fast` extra to also install numba, which compiles the inner power-method loop (mcpca runs without it, more slowly):

```bash
pip install "mcpca[fast]"
```

To work on the code, or to run the paper's experiments in `applications/` and `benchmarks/`, clone this repository and install it in editable mode:

```bash
git clone https://github.com/QWE123665/MCPCA.git
cd MCPCA
pip install -e ".[fast,test]"
pytest tests
```
---


## What MCPCA learns

Given `k` datasets sharing `p` features, MCPCA learns the following objects.

---

#### Shared components (MCPCs): matrix `A`

The matrix

![equation](https://latex.codecogs.com/svg.image?&space;A\in\mathbb{R}^{p\times&space;r})

contains the **multi-context principal components (MCPCs)**. Each column of `A`
is a feature-space direction shared across all contexts.

Unlike standard PCA:
- components are learned jointly across contexts
- components are not required to be orthogonal

#### Context loadings: matrix `B`

The matrix

![equation](https://latex.codecogs.com/svg.image?&space;B\in\mathbb{R}^{k\times&space;r})

encodes how strongly each shared component appears in each context

Interpretation:
- rows correspond to contexts
- columns correspond to shared components
- `B[i, j]` measures the strength of component `j` in context `i`


After fitting the model, the components are available as:

```python
A = model.components_  # shared components (A)
B = model.loadings_    # context loadings (B)
```

## Basic usage

The main sklearn-style entry point is `mcpca.MCPCA`. You pass in a list of context datasets, each a numpy array, fit the model, then optionally transform the data and visualize context loadings.

A synthetic data illustration is available at tests/test.py .

### 1. Prepare your data

The data in each context should be a 2D NumPy array of shape `(N_i, p)` with the **same number of features** `p` across contexts:

```python
import numpy as np
from mcpca import MCPCA

# Example: three contexts
X_list = [X1, X2, X3]
```

### 2. Fit the model and get A, B

```python
model = MCPCA(
	n_components=4,         # rank r
	input="data",           # or "covariance" / "tensor", see section 5
	random_state=0,         # seeds the random initializations
	verbose=True,           # time estimates and a progress bar; False for silent
)

model.fit(X_list)

# Shared components A (multi-context PCs)
A = model.components_   # shape (p_features, r)

# Context loadings B
B = model.loadings_     # shape (k_contexts, r)
```

Here:

- `A` contains the shared directions (MCPCs) across contexts.
- `B` tells you how strongly each context loads onto each component.

To choose the rank, see [Rank selection](#6-rank-selection).

### 2b. High-dimensional data: PCA preprocessing

With many features (e.g. thousands of genes), reduce all contexts to one shared PCA space first, choose the rank there, then fit. Passing the fitted PCA to the model lets it do the bookkeeping: it takes the original features in and returns components in the original features.

```python
import numpy as np
import mcpca

# 1. One PCA fit to all contexts' samples (pooled mean, no scaling)
pre = mcpca.pca_reduce(X_list, n_components=1000, random_state=0)
pre.scores                      # list: one (n_i, 1000) array per context, in the order of X_list
pre.explained_variance_ratio    # (1000,) variance explained by each PC

# 2. Choose the rank in PC space (see Rank selection below)
results = mcpca.run_rank_selection(
	mcpca.cov_tensor(pre.scores), 1, 40,
	raw_data=np.vstack(pre.scores),
	raw_groups=np.repeat(np.arange(len(X_list)), [len(Z) for Z in pre.scores]),
)
scores = mcpca.robustness_scores(results, threshold=0.9)

# 3. Fit on the original features with the PCA attached
model = mcpca.MCPCA(n_components=r, pca=pre, random_state=0).fit(X_list)
model.components_               # (n_features, r): components in the original features
model.loadings_                 # (k_contexts, r)
model.transform(X_list)         # per-sample scores, original features in (section 3)

# 4. Keep the PCA basis
pre.save("pca_basis.npz")       # mcpca.PCAReduction.load("pca_basis.npz") restores it
```

Notes:

- The model decomposes the covariances of the PC scores, the same tensor as in step 2, and maps the components back with `pre.to_features` (`pre.components.T @ A`). `model.components_pc_` keeps them in PC space.
- `pre.components` (PCs x features, orthonormal rows) and `pre.mean` are the PCA basis; `pre.transform(X_list)` puts samples in the PC space.
- `fit_rows=` fits the PCA on a subset of the stacked samples (row indices, contexts in order) and then projects all of them, for data with too many samples.
- The PCA is scikit-learn's `PCA`; for large data it uses a randomized solver, so fix `random_state` for reproducible PCs. Other `PCA` arguments (e.g. `svd_solver="full"`) can be passed to `pca_reduce`.

`example_preprocessing.py` runs this workflow on simulated data with 2000 features and a known rank (about 10 seconds): `python example_preprocessing.py`. `example.py` shows the same steps without PCA.

### 3. Transform data (scores per sample)

Use `transform` to project each sample in each context into the MCPC space:

```python
Z_list = model.transform(X_list)

Z1, Z2, Z3 = Z_list  # each has shape (N_i, r)
```

Setting `return_list=False` instead concatenates all Z_i vertically and returns the concatenated array and context indices:

```python
Z_all, ctx = model.transform(X_list, return_list=False)
```

You can also call `fit_transform` in one step:

```python
Z_list = model.fit_transform(X_list)
```

By default each sample's scores are fitted on all components together: for a centered sample x, z is the least-squares solution of x ≈ A z (`scores="joint"`). With `scores="single"`, each component is scored on its own, z = Aᵀx. The two agree when the components are orthogonal; where components overlap, joint scores assign shared signal to one of them while single scores let them share it.

```python
Z_list = model.transform(X_list, scores="single")
```

With PCA preprocessing through `pca=` (section 2b), `transform` also takes the original features, and Z means the same thing.

### 4. Visualization

Heatmap of the context loadings B, contexts as rows and components as columns:

```python
import mcpca

mcpca.plot_B(model.loadings_)                          # the loadings as they are
mcpca.plot_B(model.loadings_, normalize="component")   # each component scaled to its largest loading
mcpca.plot_B(model.loadings_, normalize="context")     # each context scaled to its largest loading
mcpca.plot_B(model.loadings_, normalize="zscore")      # each component standardized (mean 0, sd 1)

mcpca.plot_B(model.loadings_, sort=True)               # components ordered by total loading, largest first
mcpca.plot_B(model.loadings_, normalize="zscore", vmin=-0.2, vmax=2)   # fix the colour range
```

Colours run white to red; `vmin` and `vmax` set the values drawn white and darkest red (by default 0 and the largest value, or the z-score range). Sorted components keep their original numbers as labels. If B is a pandas DataFrame, its index and columns label the contexts and components. `plot_B` returns the Matplotlib `Axes` and accepts `ax=` to draw into an existing figure. For other plots, use `model.loadings_` and `model.components_` directly.

### 5. Covariance matrix mode

MCPCA can also be applied directly to covariance matrices rather than raw data. This mode is useful when only second-order statistics are available or when raw data cannot be stored or shared.

Suppose `M_list` is a list of covariance matrices, one per context, each of shape `(p, p)`:

```python
import mcpca

model = mcpca.MCPCA(n_components=r, input="covariance").fit(M_list)
A, B = model.components_, model.loadings_
```

If the covariances are already stacked into a `(p, p, k)` tensor `T`, use `input="tensor"` and `fit(T)`.

The same fits are available as plain functions that return `(A, B)` directly: `mcpca.fit_covariance(M_list, r)` and `mcpca.fit_tensor(T, r)`.

### 6. Rank selection

`run_rank_selection` scores each candidate rank on three criteria: agreement across random initializations, persistence of the components at a higher rank, and agreement under bootstrap resampling. `robustness_scores` combines them into one score per rank; pick the largest rank whose score stays high.

```python
import mcpca

T = mcpca.cov_tensor(X_list)  # or np.stack(M_list, axis=2)
results = mcpca.run_rank_selection(
	T, 1, 10,
	raw_data=np.vstack(X_list),                                # optional: enables the bootstrap criterion
	raw_groups=np.repeat(np.arange(len(X_list)), [len(X) for X in X_list]),
	html=True,                                                 # interactive page with a threshold slider
)
scores = mcpca.robustness_scores(results, threshold=0.9)  # {rank: score}
```

Without raw data, pass `context_sizes` (samples per context) for a Wishart bootstrap, or neither to skip the bootstrap criterion. The same computation is available from the command line: `python -m mcpca.rank_selection T.npy 1 10 --html`.



## Acknowledgements

The tensor solver (`src/mcpca/_spm.py`, with `_utils.py` and `_compile.py`) is adapted from the [SPM repository](https://github.com/joaompereira/SPM) by João M. Pereira and Joe Kileel (MIT License; its notice is included in [`LICENSE`](https://github.com/QWE123665/MCPCA/blob/main/LICENSE)). It implements the subspace power method of

- J. Kileel, J. M. Pereira, [Subspace power method for symmetric tensor decomposition](https://doi.org/10.1007/s11075-025-02165-y), *Numerical Algorithms*, 2025.
- K. Wang, J. M. Pereira, J. Kileel, A. Seigal, [Multi-subspace power method for decomposing all tensors](https://arxiv.org/abs/2510.18627), arXiv:2510.18627, 2025.

## Citation

If you use MCPCA in your research, please cite the associated paper:

```bibtex
@article{mcpca2025,
  title={Multi-Context Principal Component Analysis},
  author={Kexin Wang, Salil Bhate, Jo\~ao M. Pereira, Joe Kileel, Matylda Figlerowicz, Anna Seigal},
  journal = {arXiv preprint arXiv:2601.15239},
  year={2025}
}
