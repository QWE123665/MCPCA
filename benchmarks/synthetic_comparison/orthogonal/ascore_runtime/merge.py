#!/usr/bin/env python3
"""
Merges the per-trial outputs in results/raw/ (results_trial<i>.csv from
run_python_methods.py, results_matlab_trial<i>.csv from
run_matlab_methods.m) into results/results.csv: one row per
(method, trial), 14 methods x 40 trials.

    python merge.py
"""
import glob
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "results", "raw")
N_TRIALS, N_METHODS = 40, 14

df = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(RAW, "results_*trial*.csv")))],
               ignore_index=True)
counts = df.groupby("method").size()
assert len(counts) == N_METHODS and (counts == N_TRIALS).all(), counts
df = df.sort_values(["trial", "method"]).reset_index(drop=True)
df.to_csv(os.path.join(HERE, "results", "results.csv"), index=False)
print(f"{len(df)} rows -> results/results.csv")
