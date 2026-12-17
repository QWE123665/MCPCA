#!/usr/bin/env python3
"""
Scores the Tensorlab NLS fits (results/matlab_nls_raw/Ahat_r<r_fit>_t<trial>.mat)
with the same non-exclusive Ascore as run_python_methods.py, combines them with
results/python_methods_results.csv, and writes per-(r_fit, method) summary
statistics (mean, median, 10%-trimmed mean and range, quartiles, min/max of
Ascore and runtime) to results/rank_misspecification_results.csv.

    python merge_and_score.py
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.io import loadmat

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from mcpca.MCPCA_core import similarity_measures  # noqa: E402

TRIALS_DIR = os.path.join(HERE, "data", "trials")
NLS_RAW_DIR = os.path.join(HERE, "results", "matlab_nls_raw")
PYTHON_CSV = os.path.join(HERE, "results", "python_methods_results.csv")
OUT_CSV = os.path.join(HERE, "results", "rank_misspecification_results.csv")

R_FITS = list(range(20, 41, 2))
N_TRIALS = 50

COLUMNS = [
    "value", "method", "n",
    "ascore_mean", "ascore_median", "ascore_trimmean", "ascore_std",
    "ascore_q25", "ascore_q75", "ascore_trimlo", "ascore_trimhi",
    "ascore_min", "ascore_max",
    "time_mean", "time_median", "time_trimmean", "time_std",
    "time_q25", "time_q75", "time_trimlo", "time_trimhi",
    "time_min", "time_max",
]


def trimmed_stats(x, trim_frac=0.1):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    k = int(np.floor(n * trim_frac))
    kept = x[k: n - k] if k > 0 else x
    return dict(
        mean=x.mean(), median=np.median(x), trimmean=kept.mean(), std=x.std(),
        q25=np.percentile(x, 25), q75=np.percentile(x, 75),
        trimlo=kept.min(), trimhi=kept.max(), min=x.min(), max=x.max(),
    )


def score_nls():
    rows = []
    for r_fit in R_FITS:
        for trial in range(N_TRIALS):
            mat_path = os.path.join(NLS_RAW_DIR, f"Ahat_r{r_fit}_t{trial}.mat")
            d = loadmat(mat_path)
            A_hat = d["A_hat"]
            elapsed = float(np.asarray(d["elapsed"]).squeeze())
            trial_mat = loadmat(os.path.join(TRIALS_DIR, f"trial_{trial}.mat"))
            A_true = trial_mat["A_true"]
            rows.append(dict(
                value=r_fit, method="NLS", trial=trial, time=elapsed,
                ascore=similarity_measures(A_true, A_hat, matching="nonexclusive")[0]))
    return pd.DataFrame(rows)


def main():
    nls_df = score_nls()
    py_df = pd.read_csv(PYTHON_CSV)
    all_df = pd.concat([nls_df, py_df], ignore_index=True)
    assert len(all_df) == len(R_FITS) * N_TRIALS * 5, \
        f"expected {len(R_FITS)*N_TRIALS*5} rows, got {len(all_df)}"

    out_rows = []
    for (value, method), grp in all_df.groupby(["value", "method"]):
        a = trimmed_stats(grp["ascore"].values)
        t = trimmed_stats(grp["time"].values)
        out_rows.append(dict(
            value=value, method=method, n=len(grp),
            ascore_mean=a["mean"], ascore_median=a["median"], ascore_trimmean=a["trimmean"],
            ascore_std=a["std"], ascore_q25=a["q25"], ascore_q75=a["q75"],
            ascore_trimlo=a["trimlo"], ascore_trimhi=a["trimhi"],
            ascore_min=a["min"], ascore_max=a["max"],
            time_mean=t["mean"], time_median=t["median"], time_trimmean=t["trimmean"],
            time_std=t["std"], time_q25=t["q25"], time_q75=t["q75"],
            time_trimlo=t["trimlo"], time_trimhi=t["trimhi"],
            time_min=t["min"], time_max=t["max"],
        ))

    out_df = pd.DataFrame(out_rows)[COLUMNS].sort_values(["value", "method"])
    out_df.to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV}: {len(out_df)} rows "
          f"({out_df.value.nunique()} r_fit values x {out_df.method.nunique()} methods)")

    print("\nNLS vs MSPM trimmed-mean ascore, by r_fit:")
    piv = out_df[out_df.method.isin(["MSPM", "NLS"])].pivot(
        index="value", columns="method", values="ascore_trimmean")
    piv["gap"] = (piv["MSPM"] - piv["NLS"]).abs()
    print(piv.round(5).to_string())


if __name__ == "__main__":
    main()
