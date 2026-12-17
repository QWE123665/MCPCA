"""
Is the 40-trial bootstrap CI of the trimmed mean trustworthy here?

Splits the 400 trials in results/context_pooling_results.csv into 10
independent batches of 40, and for every (tie, mean_spread, grouping,
r_fit) cell compares:
  * the empirical SD of the 10 batch trimmed means (the true sampling SD of
    a 40-trial trimmed mean) against the SD implied by the bootstrap CI
    (width / (2 * 1.96)), averaged over batches;
  * coverage: the fraction of the 10 x n_cells batch bootstrap 95% CIs that
    contain the 400-trial trimmed mean (the reference value).
The 400-trial reference includes the trials in each batch, so coverage is
biased slightly upward; the reference's own SE is ~SD/sqrt(10).

Writes results/bootstrap_validation.csv.
"""
import os

import numpy as np
import pandas as pd

from make_figures import trimmed_mean, boot_ci

HERE = os.path.dirname(os.path.abspath(__file__))
BATCH = 40


def main():
    df = pd.read_csv(os.path.join(HERE, "results", "context_pooling_results.csv"))
    assert df.trial.nunique() == 400
    # broadcast the mean-independent unpooled reference like make_figures does
    ref = df[df.grouping == "k=12"]
    pooled = df[df.grouping != "k=12"].assign(mean_spread=lambda d: d.mean_spread.astype(float))

    rows = []
    for key, d in pooled.groupby(["tie", "mean_spread", "grouping", "r_fit"]):
        rows.append((key, d.sort_values("trial").ascore.values))
    for r in sorted(ref.r_fit.unique()):
        rows.append((("all", np.nan, "k=12", r),
                     ref[ref.r_fit == r].sort_values("trial").ascore.values))

    out = []
    for key, x in rows:
        ref_val = trimmed_mean(x)
        batches = x.reshape(-1, BATCH)
        means = np.array([trimmed_mean(b) for b in batches])
        cis = np.array([boot_ci(b, seed=i) for i, b in enumerate(batches)])
        out.append(dict(tie=key[0], mean_spread=key[1], grouping=key[2], r_fit=key[3],
                        ref=ref_val, emp_sd=means.std(ddof=1),
                        boot_sd=np.mean((cis[:, 1] - cis[:, 0]) / (2 * 1.96)),
                        coverage=np.mean((cis[:, 0] <= ref_val) & (ref_val <= cis[:, 1]))))
    R = pd.DataFrame(out)
    R.to_csv(os.path.join(HERE, "results", "bootstrap_validation.csv"), index=False)

    informative = R[R.emp_sd > 1e-4]  # drop cells with essentially no spread
    print(f"{len(R)} cells ({len(informative)} with non-trivial spread)")
    print(f"overall coverage of nominal 95% CI: {R.coverage.mean():.3f} "
          f"(informative cells: {informative.coverage.mean():.3f})")
    print(f"median boot_sd / emp_sd: {(informative.boot_sd / informative.emp_sd).median():.2f}")
    print(informative.groupby("grouping")[["coverage"]].mean().round(3))


if __name__ == "__main__":
    main()
