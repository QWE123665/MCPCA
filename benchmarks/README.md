# Benchmarks

Two scripts, both timing `spm_21sym` (`t_svd`) and the batched-NNLS step
(`t_nnls`, see `MCPCA_core._nnls_batch`) separately on synthetic tensors with
an exact rank-`r` structure. Every `(p, r, k)` triple used is an **exact**
integer factorization of its target `p*k*r` product — no rounding drift.
Results write incrementally (safe to interrupt/resume).

Both scripts call `spm_21sym(T, r)` with **no overridden kwargs** — true
production defaults (`maxiter=5000, ntries=3, gradtol=1e-14`), exactly what
`MCPCA_decompose(T, r)` and the paper notebooks themselves use. Earlier
versions of both scripts used a reduced `maxiter=300, ntries=1` budget to
keep the full runs affordable; those results are preserved as
`*_maxiter300.csv` (not regenerated, kept for comparison). Measured directly,
the reduced budget only under-times things by ~1.1–1.6x on these
near-exact-rank synthetic tensors (`gradtol` triggers early exit well before
300 iterations in most configs) and doesn't meaningfully change the fitted
p/r/k exponents — see the artifact for the side-by-side comparison. One
exception: the noise-sensitivity ANOVA (below) *is* sensitive to this
setting, because a hard iteration cap can mask a noise-dependent difference
in convergence rate that only shows up once the power method is allowed to
actually run to convergence.

Together they back
[this artifact](https://claude.ai/code/artifact/87c51fec-6502-49ba-81da-ecee03aaf5f6),
which also reports reconstruction-error ("noise level") readouts for the
paper's real/proxy experiments (real MNIST digits, and same-shape synthetic
proxies for the human/monkey and TCGA experiments where real data wasn't
available locally).

## `benchmark_pkr_grid.py` → `pkr_grid_results.csv`

The main scaling grid: `p ∈ {60,120,180}` × `r/p ∈ {0.05, 0.10, 0.20, 1/3}`
× 6 exact `p*k*r` targets per ratio (~10⁴–10⁷) × 3 repeats = 216 runs.
Fits separate `p`, `k`, `r` exponents for `t_svd` and `t_nnls`.

Predecessor: `pkr_grid_results_preopt.csv` (pre-batched-NNLS code) and
`pkr_grid_results_maxiter300.csv` (batched NNLS, but reduced maxiter/ntries
budget) are both preserved for comparison but not plotted in the current
artifact version.

## `benchmark_pkr_noise.py` → `pkr_noise_results.csv`

Does injected tensor noise level change that scaling? Same exact-`(p,r,k)`
scheme restricted to ratio=0.20, across 5 target levels × 3 `p` values ×
5 noise levels (1e-4–2e-1) × 5 repeats = 375 runs. Analyzed with a
one-way ANOVA per config, Benjamini–Hochberg corrected across all 15.

The top noise level, 2e-1, was added to match the ~20–25% reconstruction
relative error actually measured on real data (real MNIST digits: 21.9%;
the real human/monkey covariance tensor: 25.7%) — `noise_rel` in this
injection scheme maps almost 1:1 onto reconstruction relative error
(measured: `noise_rel=0.2` → `rel_error≈0.195`).

At true defaults, over the full 1e-4–2e-1 range: **12/15 configs
significant for t_svd, 3/15 for t_nnls** — a real effect once noise is
pushed out to where real data actually sits, not the "roughly
noise-invariant" read the narrower 1e-4–1e-1 sweep gave (4/15, 0/15 — see
the module docstring and the artifact for the mechanism). Predecessor:
`pkr_noise_results_maxiter300.csv` (reduced budget, only the 1e-4–1e-1
range; also predates the `_nnls_batch` optimization — that script version
still timed the original unbatched per-context `nnls()` loop).

```
python3 benchmarks/benchmark_pkr_grid.py
python3 benchmarks/benchmark_pkr_noise.py
```
