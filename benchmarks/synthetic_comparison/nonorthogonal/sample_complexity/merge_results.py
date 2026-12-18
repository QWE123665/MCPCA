#!/usr/bin/env python3
"""
Merges the per-sample-size CSVs of run_python_methods.py and
run_matlab_methods.m (results/raw/*_N<idx>.csv) into
results/sample_complexity_runs.csv, and summarises Ascore and runtime per
(N, method) as median and interquartile range into
results/sample_complexity_summary.csv. Warns about (N, method) cells with
fewer than 20 repeats.

    python merge_results.py [raw_dir]
"""
import glob
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
RUNS = os.path.join(RESULTS, "sample_complexity_runs.csv")
SUMMARY = os.path.join(RESULTS, "sample_complexity_summary.csv")


def summarize(runs):
    g = runs.groupby(["N", "method"])
    return pd.DataFrame({
        "n": g.size(),
        "median": g.ascore.median(), "q25": g.ascore.quantile(0.25), "q75": g.ascore.quantile(0.75),
        "time_median": g.time.median(), "time_q25": g.time.quantile(0.25), "time_q75": g.time.quantile(0.75),
    }).reset_index()


def main():
    raw_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS, "raw")
    files = sorted(glob.glob(os.path.join(raw_dir, "*_N*.csv")))
    if not files:
        raise SystemExit(f"no *_N<idx>.csv files in {raw_dir}")
    runs = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    runs = runs.sort_values(["N", "method", "rep"]).reset_index(drop=True)
    runs.to_csv(RUNS, index=False)
    print(f"{len(runs)} runs, {runs.method.nunique()} methods, {runs.N_idx.nunique()} sample sizes -> {RUNS}")

    summary = summarize(runs)
    short = summary[summary.n < 20]
    if len(short):
        print("WARNING: fewer than 20 repeats in\n", short[["N", "method", "n"]].to_string(index=False))
    summary.to_csv(SUMMARY, index=False)
    print(f"-> {SUMMARY}")


if __name__ == "__main__":
    main()
