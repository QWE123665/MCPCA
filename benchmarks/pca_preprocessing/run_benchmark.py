"""
PCA dimension reduction before decomposing, from raw data: for large p,
decompose directly, or PCA-reduce the DATA to p_reduced < p dimensions first?
The experiment starts from raw Gaussian samples, as in a real MCPCA analysis.

Ground truth. p=1000 features, k=50 contexts, r=20 components. A* is
p x r with N(0,1) entries and unit-norm columns. Each context i has its own
sparse non-negative loading B_i (each entry active w.p. 0.5, value |N(0,1)|;
redrawn until every component is active in some context) and component
scales lam_j = exp(2 u_j - 1), u_j ~ U(0,1); w_i = lam * B_i. Non-negativity
is needed to sample from N(0, A diag(w_i) A^T).

Data. N_SAMPLES = 5000 raw samples per context, x = A (sqrt(w_i) * g) with
g ~ N(0, I_r), i.e. x ~ N(0, A diag(w_i) A^T); every sample lies in the
r-dimensional span of A*. S_i is the context's sample covariance (centered on
its own mean).

Direct: decompose {S_i} at rank r with spm_21sym -> A_full.

PCA reduction (standard PCA of the pooled data). V = the top-p_reduced
eigenvectors of the sample covariance of ALL k * N_SAMPLES samples stacked
together (centered on the global mean). Projecting the data onto V and taking
per-context covariances equals V^T S_i V, which is what is computed. The
reduced tensor is decomposed with spm_21sym and lifted back, A_lifted =
V @ A_red.
  * p_reduced >= r: decompose at rank r, one-to-one greedy matching scores.
  * p_reduced <  r: a p_reduced-dimensional space has at most p_reduced
    directions, so decompose at rank p_reduced and score each reference
    component by its best |cosine| among the fitted columns, without
    exclusive assignment (fewer fitted than reference components breaks
    one-to-one matching).

Per (trial, p_reduced): sim_lifted_vs_full, sim_lifted_vs_true, and
sim_full_vs_true (direct decomposition vs the truth; the same for every
p_reduced within a trial).

Each trial is seeded by its index: default_rng(trial) draws the data, and
every spm_21sym call gets random_state=trial, so reruns give identical
numbers. Output is written trial by trial (a trial is only written once
complete) and is resumable.

    python run_benchmark.py --trials 40 --workers 4      # -> results/pca_preprocessing_results.csv
"""
import sys
import os
import csv
import argparse
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

import numpy as np
from mcpca.SPM21 import spm_21sym
from mcpca.MCPCA_core import similarity_measures


P, K, R = 1000, 50, 20
N_SAMPLES = 5000
LOADING_DENSITY = 0.5
N_TRIALS = 40
P_REDUCED = [5, 8, 10, 12, 15, 18, 20, 21, 25, 30, 40, 50, 65, 80, 100, 130, 160, 200]

OUT_PATH = os.path.join(HERE, "results", "pca_preprocessing_results.csv")
FIELDNAMES = ["trial", "p_reduced", "rank_fit", "sim_lifted_vs_full", "sim_lifted_vs_true",
              "sim_full_vs_true"]


def make_ground_truth(rng):
    """A* (P x R) and the per-context loadings W (K x R), w_i = lam * B_i."""
    A = rng.standard_normal((P, R))
    A /= np.linalg.norm(A, axis=0, keepdims=True)
    lam = np.exp(2 * rng.uniform(size=R) - 1)
    while True:
        mask = rng.random((K, R)) < LOADING_DENSITY
        if mask.any(axis=0).all():
            break
    return A, lam * (mask * np.abs(rng.standard_normal((K, R))))


def sample_statistics(A, W, rng):
    """Per-context sample covariances S (P, P, K) and the covariance of all
    K * N_SAMPLES samples pooled (global mean removed). Streams one context at
    a time so the raw data is never all in memory; the pooled covariance is
    assembled exactly from the per-context moments."""
    S = np.empty((P, P, K))
    means = np.empty((K, P))
    for i in range(K):
        X = (rng.standard_normal((N_SAMPLES, R)) * np.sqrt(W[i])) @ A.T
        means[i] = X.mean(axis=0)
        S[:, :, i] = np.cov(X, rowvar=False)
    dm = means - means.mean(axis=0)
    total = K * N_SAMPLES
    pooled = ((N_SAMPLES - 1) * S.sum(axis=2) + N_SAMPLES * dm.T @ dm) / (total - 1)
    return S, pooled


def reduce_tensor(V, S):
    """S_red[:, :, i] = V^T S_i V, as two matmuls (a naive 3-tensor einsum is
    far slower)."""
    p, _, k = S.shape
    pp = V.shape[1]
    X = (V.T @ S.reshape(p, -1)).reshape(pp, p, k)
    Z = V.T @ X.transpose(1, 0, 2).reshape(p, pp * k)
    return Z.reshape(pp, pp, k).transpose(1, 0, 2)


def score(A_ref, A_hat):
    matching = "global" if A_hat.shape[1] >= A_ref.shape[1] else "nonexclusive"
    return similarity_measures(A_ref, A_hat, matching=matching)[0]


def run_trial(trial, p_reduced=P_REDUCED):
    rng = np.random.default_rng(trial)
    A_true, W = make_ground_truth(rng)
    S, pooled = sample_statistics(A_true, W, rng)

    A_full, _ = spm_21sym(S, R, random_state=trial)
    sim_full_vs_true = similarity_measures(A_true, A_full, matching="global")[0]

    _, evecs = np.linalg.eigh(pooled)
    evecs = evecs[:, ::-1]                        # descending eigenvalue order

    rows = []
    for pp in p_reduced:
        V = evecs[:, :pp]
        rank = min(pp, R)
        A_red, _ = spm_21sym(reduce_tensor(V, S), rank, random_state=trial)
        A_lifted = V @ A_red
        rows.append(dict(trial=trial, p_reduced=pp, rank_fit=rank,
                         sim_lifted_vs_full=score(A_full, A_lifted),
                         sim_lifted_vs_true=score(A_true, A_lifted),
                         sim_full_vs_true=sim_full_vs_true))
    return rows


def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                done.add(int(row["trial"]))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=N_TRIALS)
    ap.add_argument("--workers", type=int, default=4,
                    help="each worker peaks near 2 GB at p=1000, k=50")
    ap.add_argument("--p-reduced", type=int, nargs="+", default=P_REDUCED)
    ap.add_argument("--out", default=OUT_PATH)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    todo = [t for t in range(args.trials) if t not in load_done(args.out)]
    print(f"{len(todo)} trials to run -> {args.out}", flush=True)

    new_file = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as f, \
            ProcessPoolExecutor(max_workers=args.workers) as pool:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if new_file:
            w.writeheader()
        for trial, rows in zip(todo, pool.map(run_trial, todo, [args.p_reduced] * len(todo))):
            w.writerows(rows)
            f.flush()
            print(f"trial {trial} done  sim_full_vs_true={rows[0]['sim_full_vs_true']:.4f}", flush=True)
    print("Done ->", args.out)


if __name__ == "__main__":
    main()
