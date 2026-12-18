# Sensitivity to rank misspecification

How much does decomposing at the wrong rank hurt MCPCA compared with the
baseline methods? Every method decomposes the same noisy tensor at
`r_fit = 20, 22, ..., 40` while the true rank is 30.

## Setup
- p = 100 features, k = 50 contexts, true rank r_true = 30; 50 trials.
- `A`: 100x30, N(0,1) entries, unit-norm columns. `B`: 50x30, each entry
  active with probability 0.5, value `|N(0,1)|`.
- Each tensor slice `T_i` is the sample covariance of N = 1000 Gaussian draws
  from `A diag(B_i) A^T` (finite-sample noise).
- Methods: MCPCA (`spm_21sym`; method key `MSPM` in the CSVs), Tensorlab NLS
  (`ccpd_nls`, random initialization; MATLAB + Tensorlab 2016-03-28), ALS
  (tensorly CP-ALS on the unconstrained tensor, 20 iterations, the two
  `A`-mode factors averaged), Jennrich (simultaneous diagonalization of
  two random contractions), PCA/SVD (top-r left singular vectors of the
  unfolded tensor). Implementations in `../methods/` and
  `../../applications/MNIST/comparison_methods/tensorlab_nls.m`.
- Score: non-exclusive Ascore, i.e. each true component's best |cosine| among
  the fitted columns, averaged over true components. (A one-to-one match is
  impossible when r_fit < r_true.)
- Figure: left, 1 - Ascore; right, runtime; both log scale. Point = 10%-trimmed
  mean over the 50 trials, error bar = range of the trimmed values; dotted
  line = r_true.

Every source of randomness is seeded: the trials with seed 1, and each fit
(MCPCA's restarts, ALS and Jennrich initializations, NLS's `randn`
initialization) with `100 * trial + r_fit`, so reruns give identical scores.

## Files
| File | |
|---|---|
| `generate_trials.py` | Ground-truth trials -> `data/trials/trial_<i>.mat` (T, A_true, B_true). Seeded, resumable. |
| `run_python_methods.py` | MCPCA, ALS, Jennrich, PCA/SVD -> `results/python_methods_results.csv`. Resumable. |
| `run_nls.m` | Tensorlab NLS -> `results/matlab_nls_raw/Ahat_r<r_fit>_t<trial>.mat`. Resumable. Finds Tensorlab through the `TENSORLAB_PATH` environment variable (default `~/MATLAB/tensorlab_2016-03-28`). |
| `merge_and_score.py` | Scores NLS, merges, summary statistics -> `results/rank_misspecification_results.csv`. |
| `make_figures.py` | Figure -> `figures/rank_misspecification.{png,pdf}`, legend -> `figures/rank_misspecification_legend.{png,pdf}`. |

`data/`, `results/` and `figures/` are git-ignored; regenerate them with

```
python generate_trials.py          # ~200 MB
python run_python_methods.py       # 2,200 fits
matlab -batch "run_nls"            # 550 fits, ~30 min
python merge_and_score.py
python make_figures.py
```
