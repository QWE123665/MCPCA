"""
Does pooling need matching means, not just matching loadings?

Pooling raw samples across contexts gives, by the law of total variance,
    Cov(pooled) = E[within-group covariance] + Cov(group means),
and the second term is generally not of the form A diag(.) A^T. So pooling
raw samples is safe only when the pooled contexts share a mean.

Setup. p=100 features, rank-r_true shared factor A (unit-norm Gaussian
columns), 12 contexts. Every context i has its OWN loading B_i (sparse,
non-negative, drawn independently), so no pooling is loading-matched; with
a shared mean, a pooled covariance is still in model form,
A diag(mean of the B_i in the group) A^T. Context i is N=1000 raw draws
from N(mu_i, A diag(B_i) A^T).

The 12 contexts can be partitioned two ways (context i = 4*u + v, u in
0..2, v in 0..3):
    "groups of 4" -- 3 groups, by u (contexts 0-3, 4-7, 8-11),
    "groups of 3" -- 4 groups, by v (contexts {v, v+4, v+8}).
The mean mu_i is tied to one of
    "g4"      -- one mean per group of 4 (shared by the 4 contexts in it),
    "g3"      -- one mean per group of 3 (shared by the 3 contexts in it),
    "context" -- an independent mean per context.
Means are N(0, I_p) draws, centered across the tied set, then rescaled by
`mean_spread` / (the std of a 12-level reference draw, centered the same
way) -- a consistent 12-level calibration regardless of how many levels a
tie actually has (3 for g4, 4 for g3), so the achieved spread is not more
noisily estimated for g4/g3 than for context. Three groupings are
decomposed:
    k=12 (unpooled)       -- one covariance per context,
    k=3  (pool groups of 4) -- concatenate the raw samples of each group,
    k=4  (pool groups of 3) -- concatenate the raw samples of each group.
Each covariance is the empirical (mean-centered) covariance of its sample
set. Unpooled covariances remove each context's own mean, so the k=12
result does not depend on mean_spread or on what mu is tied to: it is
computed once per trial and serves as the common reference line.

Each tensor is decomposed with MSPM (spm_21sym) at several fit ranks
r_fit >= r_true. For r_fit > r_true the extra components are surplus; the
score is the greedy one-to-one column-matched |cosine| of each TRUE
component to the fitted columns (higher is better, 1 = exact recovery).

Common random numbers: within a trial, A, the loadings, the sample noise
and the unit-scale mean directions are fixed, and only mean_spread
rescales the means. Curves across mean_spread are therefore paired.
Each decomposition's random restarts are seeded from the trial index and
its cell (decomposition_seed). At r_fit > r_true the surplus components are
not determined by the data, so a single score there can still differ between
machines (CPU, BLAS build); the trial-averaged curves do not.

Output: results/context_pooling_results.csv, one row per (trial, tie, spread,
grouping, r_fit), written incrementally and resumable (a trial is only
written once complete, so rerunning skips finished trials). Trials are
seeded by their index. Summary and figures: make_figures.py.

    python run_benchmark.py --workers 8        # 400 trials
"""
import sys
import os
import csv
import argparse
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np
from mcpca.SPM21 import spm_21sym
from mcpca.MCPCA_core import similarity_measures

P = 100
R_TRUE = 10
N_CONTEXTS = 12
GROUP4 = np.arange(N_CONTEXTS) // 4   # 3 groups of 4: contexts 0-3, 4-7, 8-11
GROUP3 = np.arange(N_CONTEXTS) % 4    # 4 groups of 3: {v, v+4, v+8}
N_SAMPLES = 1000
LOADING_DENSITY = 0.5
N_TRIALS = 400
R_FITS = [10, 15, 20, 25]
MEAN_SPREADS = [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4]
TIES = ["g4", "g3", "context"]

OUT_PATH = os.path.join(os.path.dirname(__file__), "results", "context_pooling_results.csv")
FIELDNAMES = ["trial", "tie", "mean_spread", "grouping", "r_fit", "ascore"]


def make_loadings(rng):
    """(N_CONTEXTS, R_TRUE) independent sparse non-negative loadings B_i,
    redrawn until every component is active in at least one context (else
    it is absent from the data and unrecoverable by construction)."""
    while True:
        mask = rng.random((N_CONTEXTS, R_TRUE)) < LOADING_DENSITY
        if mask.any(axis=0).all():
            return mask * np.abs(rng.standard_normal((N_CONTEXTS, R_TRUE)))


def unit_mean_directions(n_levels, rng, scale):
    """n_levels vectors in R^P: N(0,1) draws, centered across levels, scaled
    by an externally supplied `scale` (not their own std) so the calibration
    of mean_spread does not depend on how many levels this tie has (3 for
    g4, 4 for g3, 12 for context)."""
    M = rng.standard_normal((n_levels, P))
    M -= M.mean(axis=0, keepdims=True)
    return M / scale


def draw_trial(seed):
    """Everything that is fixed within a trial."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((P, R_TRUE))
    A /= np.linalg.norm(A, axis=0, keepdims=True)
    L = make_loadings(rng)

    # zero-mean samples from N(0, A diag(L[i]) A^T), shape (12, N, P)
    Z = rng.standard_normal((N_CONTEXTS, N_SAMPLES, R_TRUE))
    X0 = (Z * np.sqrt(L)[:, None, :]) @ A.T

    # Scale calibration always based on N_CONTEXTS=12 levels, so mean_spread
    # is pinned to a consistently well-estimated std regardless of tie.
    ref = rng.standard_normal((N_CONTEXTS, P))
    ref -= ref.mean(axis=0, keepdims=True)
    scale = ref.std()

    dirs = {
        "g4": unit_mean_directions(3, rng, scale)[GROUP4],
        "g3": unit_mean_directions(4, rng, scale)[GROUP3],
        "context": unit_mean_directions(N_CONTEXTS, rng, scale),
    }
    return A, X0, dirs


def cov_tensor(groups):
    """Stack empirical covariances of a list of (n_i, P) sample sets."""
    return np.stack([np.cov(g, rowvar=False) for g in groups], axis=2)


def decomposition_seed(trial, tie, spread, grouping, r_fit):
    """Seed for spm_21sym's random restarts, fixed by the trial and the cell
    (tie, spread, grouping, r_fit), independent of the order cells run in."""
    key = [trial, (["all"] + TIES).index(tie),
           0 if spread == "all" else MEAN_SPREADS.index(spread) + 1,
           ["k=12", "k=3", "k=4"].index(grouping), r_fit]
    return int(np.random.SeedSequence(key).generate_state(1)[0])


def score(A_true, T, r_fit, seed):
    A_hat, _ = spm_21sym(T, r_fit, random_state=seed)
    return similarity_measures(A_true, A_hat)[0]


def run_trial(trial):
    """All rows for one trial. Data seeded by the trial index; each
    decomposition by decomposition_seed."""
    A, X0, dirs = draw_trial(trial)
    rows = []

    def emit(tie, spread, grouping, T):
        for r_fit in R_FITS:
            rows.append(dict(trial=trial, tie=tie, mean_spread=spread,
                             grouping=grouping, r_fit=r_fit,
                             ascore=score(A, T, r_fit, decomposition_seed(
                                 trial, tie, spread, grouping, r_fit))))

    # Unpooled reference: per-context centering makes it mean-independent.
    T12 = cov_tensor(list(X0))
    for r_fit in R_FITS:
        rows.append(dict(trial=trial, tie="all", mean_spread="all",
                         grouping="k=12", r_fit=r_fit,
                         ascore=score(A, T12, r_fit, decomposition_seed(
                             trial, "all", "all", "k=12", r_fit))))

    for tie in TIES:
        for spread in MEAN_SPREADS:
            X = X0 + spread * dirs[tie][:, None, :]
            by4 = [np.concatenate(X[GROUP4 == g]) for g in range(3)]
            by3 = [np.concatenate(X[GROUP3 == g]) for g in range(4)]
            emit(tie, spread, "k=3", cov_tensor(by4))
            emit(tie, spread, "k=4", cov_tensor(by3))
    return rows


def load_done(out_path):
    done = set()
    if os.path.exists(out_path):
        with open(out_path, newline="") as f:
            for row in csv.DictReader(f):
                done.add(int(row["trial"]))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--trials", type=int, default=N_TRIALS)
    ap.add_argument("--out", default=OUT_PATH)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    done = load_done(args.out)
    todo = [t for t in range(args.trials) if t not in done]
    print(f"{len(todo)} trials to run ({len(done)} already in {args.out})",
          flush=True)

    write_header = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as f, \
            ProcessPoolExecutor(max_workers=args.workers) as pool:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        # A trial's rows are written together, only once the whole trial
        # finished, so "trial in file" means "trial complete" for resume.
        for trial, rows in zip(todo, pool.map(run_trial, todo)):
            writer.writerows(rows)
            f.flush()
            print(f"trial {trial} done ({len(rows)} rows)", flush=True)
    print("Done ->", args.out)


if __name__ == "__main__":
    main()
