# Benchmarks

Synthetic experiments that test MCPCA's accuracy, runtime and robustness.
Each folder is self-contained: a README describing the setup, scripts that run
the experiment (with SLURM `submit*.sbatch` launchers for the large ones), and a
`make_figures.py` that draws the figure from the results. Results, trial
tensors and figures are git-ignored; each README says how to regenerate them.

| Folder | Question |
|---|---|
| [`synthetic_comparison/nonorthogonal/`](synthetic_comparison/nonorthogonal/) | MCPCA vs 12 other methods with a non-orthogonal shared factor A (p = 100, k = 50, r = 60) |
| &nbsp;&nbsp;[`ascore_runtime/`](synthetic_comparison/nonorthogonal/ascore_runtime/) | 1 - Ascore against runtime, one dot per trial (plots the pkr sweep's p = 100 runs) |
| &nbsp;&nbsp;[`sample_complexity/`](synthetic_comparison/nonorthogonal/sample_complexity/) | 1 - Ascore against the number of samples per context |
| &nbsp;&nbsp;[`reconstruction_error/`](synthetic_comparison/nonorthogonal/reconstruction_error/) | How well the fitted model reproduces the population and sample covariances |
| [`synthetic_comparison/pkr_sweep/`](synthetic_comparison/pkr_sweep/) | Ascore and runtime as p, k and r vary one at a time around p = 100, k = 50, r = 60 |
| [`synthetic_comparison/orthogonal/`](synthetic_comparison/orthogonal/) | The same comparison with orthonormal A: Ascore vs runtime and sample complexity (Supplementary Figure S2B-C) |
| [`scalability/`](scalability/) | Runtime against p · k · r², on synthetic tensors and the real datasets |
| [`rank_misspecification/`](rank_misspecification/) | Accuracy when decomposing at the wrong rank |
| [`context_pooling/`](context_pooling/) | Whether pooling raw samples across contexts requires the contexts to share a mean |
| [`pca_preprocessing/`](pca_preprocessing/) | Decomposing raw data directly vs PCA-reducing it first |

## Shared code

[`methods/`](methods/) holds the code the synthetic comparisons and the rank
misspecification experiment share:

- `benchmark_algorithm_comparison.py`: the Python implementations of every
  compared method, ground-truth generation and finite-sample noise.
- `generate_distinct_B.py`: rejection sampler for sparse non-negative loadings
  B with no empty or collinear columns.
- `ascore.m`, `tensorlab_nls_svdinit.m`, `tensorlab_nls_jennrichinit.m`: the
  MATLAB-side score and the two warm-started Tensorlab NLS variants.

## Requirements

- The `mcpca` package from `../src` (the scripts add it to `sys.path`).
- numpy, scipy, pandas, matplotlib; tensorly for the Python ALS; numba
  (optional) speeds up QRJ1D.
- MATLAB with Tensorlab 2016-03-28 for the Tensorlab methods
  (`synthetic_comparison/`, `rank_misspecification/`). Their wrappers live in
  `../applications/MNIST/comparison_methods/`.
