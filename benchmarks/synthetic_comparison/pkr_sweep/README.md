# Ascore and runtime across p, k and r

How do accuracy and runtime change with the number of features p, contexts k
and components r? MCPCA against 12 other methods, varying one dimension at a
time around the baseline p=100, k=50, r=60.

![figure](figures/pkr_sweep.png)

## Setup

- **Sweeps** (33 points):
  - p in {60, 80, 100, 125, 150, 200, 250, 300, 350, 400}, k=50, r=60
  - k in {10, 20, 35, 50, 75, 100, 150, 200, 300, 400, 800}, p=100, r=60
  - r in {10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100}, p=100, k=50
- **Ground truth** (40 trials per point, `generate_ground_truth_fig2b_v2` in
  `../../methods/benchmark_algorithm_comparison.py`): A is p x r with N(0,1)
  entries and unit-norm columns (not orthogonal). B is k x r sparse
  non-negative: each entry active with probability `required_density(k, r)`
  (at least 0.2), value |N(0,1)|, redrawn until no column is empty and no two
  columns are collinear. Context i has covariance A diag(B_i) A^T.
- **Noise:** each context's covariance is replaced by the sample covariance
  of N=1000 Gaussian draws.
- **Methods** (all fit at the true r):
  - Python (`run_python_methods.py`): MCPCA, Jennrich, PCA-SVD, HOGSVD,
    FFDIAG, QRJ1D, PCA-STACK, PCA-C
  - MATLAB (`run_matlab_methods.m`, Tensorlab 2016-03-28): NLS
    (`ccpd_nls`) with random, SVD and Jennrich initialisation, MINF
    (`ccpd_minf`), ALS (`cpd_als`)
- **Score:** Ascore, greedy one-to-one match of each true component (in
  order) to a distinct fitted column by |cosine|, averaged over components
  (`mcpca.similarity_measures`, `../../methods/ascore.m`). Runtime is the
  wall-clock time of the fit.
- **Figure:** median over the 40 trials, error bars = interquartile range.

The point p=100 (k=50, r=60) of the p sweep also feeds the Ascore-vs-runtime
scatter in `../nonorthogonal/ascore_runtime/`.

## Files

| File | What it does |
|---|---|
| `run_python_methods.py` | One point: draws the 40 trials, fits the Python methods -> `results_<sweep>_<value>.csv`, and saves the tensors for MATLAB -> `tensors_<sweep>_<value>.mat`. Resumable. |
| `run_matlab_methods.m` | One point: fits the Tensorlab methods on the saved tensors -> `results_matlab_<sweep>_<value>.csv`. Resumable. |
| `submit_python.sbatch`, `submit_matlab.sbatch` | SLURM arrays, one task per point (0-32). |
| `merge_results.py` | Merges the per-point CSVs -> `results/pkr_sweep_runs.csv`, median and IQR -> `results/pkr_sweep_summary.csv`. |
| `make_figures.py` | `figures/pkr_sweep.{png,pdf}`. |

The sbatch files are set up for Harvard's FASRC cluster:

- `OUT_DIR` defaults to `/n/netscratch/aseigal_lab/Everyone/$USER/pkr_sweep`, our lab's
  scratch space. Elsewhere, point it at your own scratch space when submitting
  (`OUT_DIR=/path/to/scratch sbatch submit_python.sbatch`, and the same for
  `submit_matlab.sbatch`), since the tensors take tens of GB.
- The conda setup (`/n/sw/Miniforge3-...`, environment `perturbseq`) is FASRC's; replace
  it with your own environment providing numpy, scipy, scikit-learn, tensorly and numba.
- `submit_matlab.sbatch` loads FASRC's MATLAB module (`matlab/R2024b-fasrc01`) and sets
  `TENSORLAB_PATH` to `$HOME/MATLAB/tensorlab_2016-03-28`; change both to match your system.

```
# on the cluster, from this folder
mkdir -p logs
sbatch submit_python.sbatch
sbatch --dependency=afterok:<python_jobid> submit_matlab.sbatch

# locally, after copying OUT_DIR's CSVs to results/raw/
python merge_results.py
python make_figures.py
```

The Python side takes about an hour for the largest points (QRJ1D grows
about as p^2); MINF dominates the MATLAB side. The tensors take tens of GB
in total. `results/` and `figures/` are not tracked in git.
