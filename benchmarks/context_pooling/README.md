# Pooling contexts: does it need matching means?

Pooling raw samples across contexts gives, by the law of total variance,
`Cov(pooled) = E[within-group covariance] + Cov(group means)`. The second
term is generally not of the form `A diag(.) A^T`, so pooling is safe only
when the pooled contexts share a mean.

## Setup

- **p = 100** features; **12 contexts**; true rank **r = 10**; fit ranks
  **r_fit = 10, 15, 20, 25** (extra components are surplus).
- Shared factor `A`: 100x10, N(0,1) entries, unit-norm columns.
- Each context has its own loading `B_i` (10 entries, each active with
  probability 0.5, value `|N(0,1)|`; redrawn until every component is active
  in at least one context). Covariance `A diag(B_i) A^T`.
- 1000 raw samples per context from `N(mu_i, A diag(B_i) A^T)`.
- **Groupings of the 12 contexts** (numbered 0-11):
  - groups of 4 (3 groups): {0-3}, {4-7}, {8-11}
  - groups of 3 (4 groups): {0,4,8}, {1,5,9}, {2,6,10}, {3,7,11}
- **Mean structures** (figure columns): the mean is shared within groups of 4,
  shared within groups of 3, or independent per context.
- **Means.** One 100-vector per unit that shares a mean (N(0,1) entries),
  centered across units, divided by the std of a reference draw of 12 such
  vectors centered the same way (so the scale does not depend on how many
  units the mean structure has), then multiplied by `mean_spread` (0, 0.05,
  0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4). Contexts in the same unit
  get the identical mean.
- **Pooling:** concatenate each group's raw samples, take one covariance.
  `k=3` pools the groups of 4 (4000 samples each), `k=4` the groups of 3
  (3000 each), `k=12` is unpooled. Unpooled covariances remove each context's
  own mean, so `k=12` is independent of mean_spread and the mean structure
  (one reference line in every panel).
- **Score (Ascore):** greedy one-to-one match of each true component to a
  distinct fitted column by `|cosine|`, mean over true components (1 = exact).
- **Trials:** 400, seeded by trial index. Within a trial, `A`, `B_i`, the
  samples and the mean directions are fixed; only the mean's scale changes.
  Each decomposition's random restarts are seeded from the trial index and
  its cell. At `r_fit = 10` scores agreed exactly between the machines tested; at
  `r_fit > 10` the surplus components are not determined by the data, so a
  single score also depends on floating-point details (CPU, BLAS build,
  library versions) and can differ between machines. The trimmed-mean curves
  and their CIs are stable: two independent 400-trial runs agree to within
  0.02 at every point.
- **Error bars:** line = 10%-trimmed mean over trials (320 of 400 kept);
  bar = 95% percentile-bootstrap CI of that trimmed mean (2000 resamples of
  trials). On 10 independent batches of 40 trials the CI covers the 400-trial
  value 95.7% of the time (`validate_bootstrap.py`).

## Files

| File | What it does |
|---|---|
| `run_benchmark.py` | Runs the experiment -> `results/context_pooling_results.csv` (126,400 rows). Resumable, one trial written at a time. |
| `submit.sbatch` | Runs `run_benchmark.py` as one 8-core FASRC job; submit it from this folder. |
| `make_figures.py` | Trimmed means + bootstrap CIs -> `results/context_pooling_summary.csv`; figures -> `figures/context_pooling.{pdf,png}` (all r_fit) and `figures/context_pooling_rfit10.{pdf,png}` (r_fit = 10). |
| `validate_bootstrap.py` | Checks the bootstrap CI against 10 batches of 40 trials -> `results/bootstrap_validation.csv`. |

`results/` and `figures/` are git-ignored; regenerate them with

```
python run_benchmark.py --workers 8   # ~1 h on 8 workers (or: sbatch submit.sbatch)
python make_figures.py
python validate_bootstrap.py
```

The results were produced on FASRC (`sbatch submit.sbatch`, Python 3.12,
numpy 2.5.3, scipy 1.18.1).

Only the score is stored per run; the fitted `A`, true `A`, and `B_i` are not
saved (they regenerate exactly from the trial seed).
