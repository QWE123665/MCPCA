# Ascore vs runtime (non-orthogonal A)

1 - Ascore against runtime for the 13 methods, one dot per trial, at
p = 100, k = 50, r = 60 with N = 1000 samples per context. Each of the 40
trials draws a fresh ground truth (see `../../pkr_sweep/README.md`). These are
the p = 100 runs of the p, k, r sweep, so there is no separate run here.

Each method's first trial is dropped (its runtime includes one-off start-up
cost), leaving 39 dots per method. Both axes log scale.

```
python make_figures.py      # reads ../../pkr_sweep/results/pkr_sweep_runs.csv -> figures/ascore_runtime.{png,pdf}
```
