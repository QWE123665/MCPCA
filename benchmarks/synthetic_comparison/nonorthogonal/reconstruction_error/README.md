# Reconstruction error (non-orthogonal A)

How well the fitted model T_hat_i = A diag(B_i) A^T reproduces the
covariances, for MCPCA and the three NLS variants, at the 18 sample sizes of
`../data/trials/` (N = 10 to 83,768; see `../README.md`). Each method fits
each T at rank 60 20 times (seeded); the fitted A and B are saved and scored
afterwards.

Relative Frobenius error ||T_hat - X|| / ||X|| against
- X = the population covariance tensor -> `figures/reconstruction_error_population.{png,pdf}`.
  The dashed line is the sample covariance tensor's own error against the population.
- X = the sample covariance tensor the methods were fit to -> `figures/reconstruction_error_sample.{png,pdf}`.

Point = median over the 20 fits, error bars = interquartile range.

| File | |
|---|---|
| `run_python_fits.py` | MCPCA fits on one sample size -> `results/fits/fits_MCPCA_N<idx>.npz` |
| `run_matlab_fits.m` | NLS, NLS SVD-init, NLS Jennrich-init fits on one sample size -> `results/fits/fits_<method>_N<idx>.mat` |
| `submit_python.sbatch`, `submit_matlab.sbatch` | SLURM arrays over the 18 sample sizes |
| `make_figures.py` | errors -> `results/reconstruction_error.csv`, and the two figures |

```
python ../generate_trials.py
mkdir -p logs
sbatch submit_python.sbatch
sbatch submit_matlab.sbatch
python make_figures.py
```
