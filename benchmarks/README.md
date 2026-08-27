# Benchmarks

`benchmark_decompose.py` times a full `spm_21sym` tensor decomposition
(SVD + power-method refinement of all `r` components) with the original
full-SVD code path vs. the new `partial_svd()` path, across sweeps of
`p` (features), `k` (contexts), and `r` (rank) — including a combined
sweep pushing `p*k*r` up to ~1.35e7. Run it with:

```
python3 benchmarks/benchmark_decompose.py
```

It writes `decompose_benchmark_results.csv` (checked in, from the run
used for the writeup) with columns `sweep, p, k, r, pkr, method, time`.

Results/plots: see the published artifact linked in the branch's PR
description, or regenerate a chart from the CSV.
