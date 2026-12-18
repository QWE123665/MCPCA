# Synthetic comparison, orthogonal A (Supplementary Figure S2B-C)

MCPCA against 13 other methods when the shared factor A has orthonormal
columns. Ground truth: p = 100 features, k = 50 contexts, rank r = 60.
`generate_ground_truth_fig2b_v2(..., orthogonal=True)` in
[`../../methods/benchmark_algorithm_comparison.py`](../../methods/benchmark_algorithm_comparison.py)
draws A with N(0,1) entries and QR-orthogonalizes its columns. It draws each
context's loadings B_i sparse and non-negative (density 0.2, values |N(0,1)|),
redrawing B until no column is empty and no two columns are collinear. The
methods see sample covariances: per context, N Gaussian samples from
N(0, A diag(B_i) A^T). Every method fits rank r = 60. Ascore greedily matches
each true column of A to a distinct fitted column by |cosine| and averages
the matches (1 = exact).

| Method | Key | Source |
|---|---|---|
| MCPCA | `MCPCA` | `run_mspm` (`spm_21sym` + NNLS) |
| NLS, MINF, ALS | `tensorlab_nls`, `tensorlab_minf`, `tensorlab_als` | Tensorlab 2016-03-28 via `applications/MNIST/comparison_methods/` |
| NLS SVD-init, NLS Jennrich-init | `tensorlab_nls_svdinit`, `tensorlab_nls_jennrichinit` | `methods/tensorlab_nls_*init.m` |
| Jacobi | `Jacobi` | `run_jacobi` (Cardoso-Souloumiac joint diagonalization) |
| FFDIAG | `FFDIAG` | `run_ffdiag_ortho` (orthogonal-constrained FFDIAG) |
| Jennrich | `Jennrich` | `run_jennrich` |
| HOGSVD | `HOGSVD` | `run_hogsvd` |
| SVD | `SVD` | `run_svd_stacked`: SVD of the raw samples of all contexts side by side |
| PCA-SVD | `PCA-SVD` | `run_pca_svd`: SVD of the tensor unfolded to p x pk |
| PCA-STACK | `PCA-STACK` | `run_pca_stack`: eigenvectors of the mean covariance |
| PCA-C | `PCA-C` | `run_pca_c`: k-means on the per-context eigenvectors |

## ascore_runtime/ (S2B)

40 trials, each with a fresh ground truth (seed 1000 + trial) and N = 1000
samples per context. The figure plots 1 - Ascore against runtime, one dot per
trial. Each method's trial 0 is left out because its runtime includes one-off
start-up costs, which leaves 39 dots per method.

```
python run_python_methods.py <trial>      # or: sbatch submit_python.sbatch  (40 tasks)
matlab -batch "run_matlab_methods(<trial>)"   #     sbatch submit_matlab.sbatch  (after the Python task)
python merge.py                           # results/raw/ -> results/results.csv
python make_figures.py                    # -> figures/ascore_runtime.{png,pdf}
```

The Python task draws the trial's tensor and saves it to
`data/trials/tensor_trial<i>.mat`, and the MATLAB task fits the same tensor.

## sample_complexity/ (S2C)

One fixed ground truth (seed 1). The per-context sample count N takes 18
values from 10 to 83,768, about four per decade. Each method runs 20 times
per N on the same tensor. The repeats differ only in the method's own
randomness, so deterministic methods repeat the same score. The figure plots
the median and interquartile range of 1 - Ascore at each N.

```
python generate_trials.py                 # -> data/trials/trial_N<idx>.mat, idx 0-17 (~150 MB)
python run_python_methods.py <N_idx>      # or: sbatch submit_python.sbatch  (18 tasks)
matlab -batch "run_matlab_methods(<N_idx>)"   #     sbatch submit_matlab.sbatch  (18 tasks)
python merge.py                           # -> results/results.csv, results/summary.csv
python make_figures.py                    # -> figures/sample_complexity.{png,pdf}
```

## Running

Python scripts import `methods/` and `src/mcpca` by relative path. The MATLAB
scripts read Tensorlab's location from the `TENSORLAB_PATH` environment
variable; the sbatch files default it to `~/MATLAB/tensorlab_2016-03-28`.
Submit the sbatch files from the experiment's own folder. All runners are
resumable and skip finished (method, trial or repeat) rows. Jacobi and FFDIAG
take 10-25 s per fit, and every other method takes a few seconds or less.

`data/`, `results/` and `figures/` are git-ignored.
