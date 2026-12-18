#!/usr/bin/env python3
"""
Merges the per-point CSVs of run_python_methods.py and run_matlab_methods.m
(results_<sweep>_<value>.csv, results_matlab_<sweep>_<value>.csv) into
results/pkr_sweep_runs.csv, and summarises Ascore and runtime per
(sweep, value, method) as median and interquartile range into
results/pkr_sweep_summary.csv. Warns about cells with fewer than 40 trials.

    python merge_results.py [raw_dir]     # default results/raw
"""
import glob
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
RUNS = os.path.join(RESULTS, "pkr_sweep_runs.csv")
SUMMARY = os.path.join(RESULTS, "pkr_sweep_summary.csv")
N_TRIALS = 40


def summarize(runs):
    g = runs.groupby(["sweep", "value", "method"])
    return pd.DataFrame({
        "n": g.size(),
        "median": g.ascore.median(), "q25": g.ascore.quantile(0.25), "q75": g.ascore.quantile(0.75),
        "time_median": g.time.median(), "time_q25": g.time.quantile(0.25), "time_q75": g.time.quantile(0.75),
    }).reset_index()


def main():
    raw_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS, "raw")
    paths = sorted(glob.glob(os.path.join(raw_dir, "results_*.csv")))
    if not paths:
        sys.exit(f"no results_*.csv in {raw_dir}")
    runs = pd.concat([pd.read_csv(p, dtype=str) for p in paths], ignore_index=True)
    runs = runs[runs.value != "value"]          # header lines repeated by a resumed MATLAB task
    for col in ("value", "trial"):
        runs[col] = runs[col].astype(int)
    for col in ("time", "ascore"):
        runs[col] = runs[col].astype(float)
    runs = runs.sort_values(["sweep", "value", "method", "trial"]).reset_index(drop=True)
    os.makedirs(RESULTS, exist_ok=True)
    runs.to_csv(RUNS, index=False)

    summary = summarize(runs)
    summary.to_csv(SUMMARY, index=False)
    short = summary[summary.n < N_TRIALS]
    if not short.empty:
        print("cells with fewer than 40 trials:\n", short[["sweep", "value", "method", "n"]].to_string(index=False))
    print(f"{len(runs)} runs, {runs.method.nunique()} methods -> {RUNS}, {SUMMARY}")


if __name__ == "__main__":
    main()
