# Scalability: runtime against p · k · r²

How does the decomposition's runtime grow with the number of features p, the
number of contexts k and the rank r? Each run times the two steps of
`mcpca.MCPCA_decompose(T, r)` with its defaults (`timing.decompose_timed`):
`spm_21sym` (`t_svd`) and the batched NNLS fit of B (`t_nnls`). The figure plots
their sum against p · k · r², for synthetic tensors and for the six real
datasets of `applications/`, with a least-squares line on the log-log scale
through the synthetic runs (slope 0.75).

## Synthetic tensors

`timing.make_tensor`: `T_i = A diag(B_i) A^T` plus noise, with A (p x r) ~ N(0,1),
B (k x r) ~ |N(0,1)|, and symmetric Gaussian noise scaled to
`noise_rel * ||T||`. In this model `noise_rel` is close to the decomposition's
relative reconstruction error.

- **Matched-noise families** (`run_matched_noise.py`, 180 runs). Six anchor
  shapes (p0, k, r0); each family's `noise_rel` is calibrated so the
  reconstruction error on the anchor equals a target error:

  | family | p0 | k | r0 | target error | noise_rel |
  |---|---|---|---|---|---|
  | mnist | 784 | 3 | 18 | 0.054 | 0.054 |
  | hm | 1000 | 5 | 24 | 0.285 | 0.305 |
  | tcga | 1000 | 30 | 32 | 0.053 | 0.054 |
  | luca | 1000 | 53 | 5 | 0.770 | 0.998 (error saturates at ~0.71) |
  | perturbseq | 1000 | 1364 | 15 | 0.640 | 0.663 |
  | bert | 768 | 12 | 10 | 0.428 | 0.470 |

  Each family runs at six values of p from 0.25 p0 to 2.5 p0, at its own k and
  noise, with r = max(2, round(p r0 / p0)); 5 repeats.
- **In-between grid** (`run_inbetween.py`, 450 runs). k in {10, 20, 100, 300,
  800} x p in {250, 550, 1000, 1300, 1800, 2500} x r in {5, 15, 30, 50}, with
  r <= min(p, k): 90 points, 5 repeats, at `noise_rel` = 0.424 (the mean over
  the six families).

## Real datasets

`time_real_datasets.py` builds each tensor as its application does and times
it at that analysis' rank and seed: MNIST (p=784, k=3, r=18), Human–monkey
(1000, 5, 24), TCGA (1000, 30, 32), LuCA (1000, 39, 12), BERT (768, 12, 10)
and Perturb-seq (1000, 1853, 15).

## Files

| File | |
|---|---|
| `timing.py` | Shared: synthetic tensor, timed decomposition, reconstruction error. |
| `run_matched_noise.py` | Matched-noise families -> `results/matched_noise/<family>.csv` (resumable). `--recalibrate` re-derives `noise_rel`. |
| `run_inbetween.py` | In-between grid, one SLURM array task per bin -> `results/inbetween/task<i>.csv` (resumable). |
| `time_real_datasets.py` | Real datasets -> `results/real_dataset_timings.json`. Needs each dataset's files under `applications/`. |
| `submit_*.sbatch` | FASRC launchers for the three scripts above. |
| `make_figures.py` | Figure -> `figures/runtime_scaling.{png,pdf}`. |

`results/` and `figures/` are git-ignored. Runtimes depend on the machine, so
every launcher runs on FASRC's `sapphire` partition with 4 cores and 4 BLAS
threads (`OMP_NUM_THREADS=4`), the synthetic sweeps and the real datasets
alike. From this folder on the cluster:

```
sbatch submit_matched_noise.sbatch              # mnist, hm, tcga, luca, bert (32 GB each)
sbatch submit_matched_noise_perturbseq.sbatch   # perturbseq family (300 GB)
sbatch submit_inbetween.sbatch                  # 20 tasks, up to ~80 GB each
sbatch submit_real_datasets.sbatch              # the six real datasets
```

then, with `results/` copied back:

```
python make_figures.py
```
