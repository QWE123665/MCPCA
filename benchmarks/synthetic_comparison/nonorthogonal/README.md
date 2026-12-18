# Synthetic comparison: non-orthogonal A

MCPCA against 12 other methods on synthetic covariance tensors with a
non-orthogonal shared factor A: p = 100 features, k = 50 contexts, r = 60
components.

| Folder | Figure | Data |
|---|---|---|
| `ascore_runtime/` | 1 - Ascore vs runtime, one dot per trial | p=100 runs of `../pkr_sweep/` (40 trials, fresh ground truth each, N=1000 samples per context) |
| `sample_complexity/` | 1 - Ascore vs number of samples per context | `data/trials/` (one ground truth, 18 sample sizes) |
| `reconstruction_error/` | reconstruction error vs number of samples, against the population and the sample covariance | `data/trials/` (the same 18 sample sizes) |

## Ground truth (`generate_trials.py`)

One fixed draw (seed 1). A: N(0,1) entries, unit-norm columns. B (k x r):
each entry active with probability 0.2, value |N(0,1)|. Context i has
covariance A diag(B_i) A^T. For each of 18 sample sizes N (`N_LIST`: 10 to
83,768, about four per decade evenly spaced on a log axis), N samples per
context are drawn and `T[:, :, i]` is their sample covariance;
`data/trials/trial_N<idx>.mat` (idx = 0..17) holds `T`, `A_true` and `N`.
Only N and the sampling noise change between sample sizes.

## Methods

| Key | Method |
|---|---|
| `MCPCA` | `mcpca.spm_21sym` |
| `tensorlab_nls` | Tensorlab `ccpd_nls` (`applications/MNIST/comparison_methods/tensorlab_nls.m`), random init |
| `tensorlab_nls_svdinit`, `tensorlab_nls_jennrichinit` | `ccpd_nls` started from the PCA-SVD or the Jennrich estimate (`../../methods/`) |
| `tensorlab_minf` | Tensorlab `ccpd_minf` |
| `ALS` | alternating least squares: tensorly CP-ALS in `sample_complexity/`, Tensorlab ALS in the pkr sweep |
| `Jennrich`, `PCA/SVD`, `HOGSVD`, `FFDIAG-nonortho`, `QRJ1D`, `PCA-STACK`, `PCA-C` | Python implementations in `../../methods/benchmark_algorithm_comparison.py` |

**Ascore**: greedy one-to-one matching of each true column of A to a distinct
fitted column by |cosine|, averaged over the true columns (1 = exact).

## Running

```
python generate_trials.py                    # data/trials/, ~70 MB
```
then follow `sample_complexity/README.md` and `reconstruction_error/README.md`
(both run on a SLURM cluster; the MATLAB side needs MATLAB R2024b and
Tensorlab 2016-03-28). `ascore_runtime/` only plots the pkr sweep's results.

`data/`, `*/results/`, `*/figures/` and `*/logs/` are git-ignored. Figure
fonts and colours come from `../plot_style.py`.
