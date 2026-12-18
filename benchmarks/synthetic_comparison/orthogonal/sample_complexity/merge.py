#!/usr/bin/env python3
"""
Merges results/raw/{python,matlab}_results_N<idx>.csv into
results/results.csv (one row per sample size, method and repeat: 18 sizes x
14 methods x 20 repeats) and summarizes Ascore per (N, method) as the median
and interquartile range in results/summary.csv.

    python merge.py
"""
import glob
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "results", "raw")
N_SIZES, N_METHODS, N_REPS = 18, 14, 20

df = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(RAW, "*_results_N*.csv")))],
               ignore_index=True)
counts = df.groupby(["N_idx", "method"]).size()
assert df.N_idx.nunique() == N_SIZES and df.method.nunique() == N_METHODS and (counts == N_REPS).all(), \
    counts[counts != N_REPS]
df = df.sort_values(["N_idx", "method", "rep"]).reset_index(drop=True)
df.to_csv(os.path.join(HERE, "results", "results.csv"), index=False)

summary = (df.groupby(["N", "method"]).ascore
           .agg(median="median", q25=lambda s: s.quantile(0.25), q75=lambda s: s.quantile(0.75))
           .reset_index())
summary.to_csv(os.path.join(HERE, "results", "summary.csv"), index=False)
print(f"{len(df)} rows -> results/results.csv, {len(summary)} rows -> results/summary.csv")
