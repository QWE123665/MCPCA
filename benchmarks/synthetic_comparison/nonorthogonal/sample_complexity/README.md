# Sample complexity (non-orthogonal A)

1 - Ascore vs the number of samples per context N, for 13 methods at the 18
sample sizes of `../data/trials/` (see `../README.md`). Each method fits each
sample size's T at rank 60 20 times; repeats vary only the algorithm's own
randomness (deterministic methods repeat identically). Every fit is seeded
from (N_idx, method, repeat), the same scheme in Python and MATLAB.

Figure: median 1 - Ascore over the 20 repeats, error bars = interquartile
range, log axes.

| File | |
|---|---|
| `run_python_methods.py` | MCPCA, ALS, Jennrich, PCA-SVD, HOGSVD, FFDIAG, QRJ1D, PCA-STACK, PCA-C on one sample size -> `results/raw/python_N<idx>.csv` (resumable) |
| `run_matlab_methods.m` | NLS, NLS SVD-init, NLS Jennrich-init, MINF on one sample size -> `results/raw/matlab_N<idx>.csv` (resumable) |
| `submit_python.sbatch`, `submit_matlab.sbatch` | SLURM arrays over the 18 sample sizes |
| `merge_results.py` | -> `results/sample_complexity_runs.csv` (one row per fit), `results/sample_complexity_summary.csv` (median, IQR of Ascore and runtime per N and method) |
| `make_figures.py` | -> `figures/sample_complexity.{png,pdf}` |

```
python ../generate_trials.py
mkdir -p logs
sbatch submit_python.sbatch            # ~30 min per task
sbatch submit_matlab.sbatch            # MINF dominates; hours per task
python merge_results.py
python make_figures.py
```
