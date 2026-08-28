# Benchmarks

Two scripts, both timing `spm_21sym` (`t_svd`) and the per-context NNLS
loop (`t_nnls`) separately on synthetic tensors with an exact rank-`r`
structure. Every `(p, r, k)` triple used is an **exact** integer
factorization of its target `p*k*r` product — no rounding drift.
Results write incrementally (safe to interrupt/resume).

Together they back
[this artifact](https://claude.ai/code/artifact/87c51fec-6502-49ba-81da-ecee03aaf5f6).

## `benchmark_pkr_grid.py` → `pkr_grid_results.csv`

The main scaling grid: `p ∈ {60,120,180}` × `r/p ∈ {0.05, 0.10, 0.20, 1/3}`
× 6 exact `p*k*r` targets per ratio (~10⁴–10⁷) × 3 repeats = 216 runs.
Fits separate `p`, `k`, `r` exponents for `t_svd` and `t_nnls`.

## `benchmark_pkr_noise.py` → `pkr_noise_results.csv`

Does injected tensor noise level change that scaling? Same exact-`(p,r,k)`
scheme restricted to ratio=0.20, across 5 target levels × 3 `p` values ×
4 noise levels (1e-4–1e-1) × 5 repeats = 300 runs. Analyzed with a
one-way ANOVA per config, Benjamini–Hochberg corrected across all 15.

```
python3 benchmarks/benchmark_pkr_grid.py
python3 benchmarks/benchmark_pkr_noise.py
```
