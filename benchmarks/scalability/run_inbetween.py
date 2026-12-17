"""
In-between grid: synthetic timings that vary k and r independently of any
one dataset, filling the gaps between the matched-noise families (which vary
only p, each at a fixed k).

Grid: k in {10, 20, 100, 300, 800}, p in {250, 550, 1000, 1300, 1800, 2500},
r in {5, 15, 30, 50}, keeping r <= min(p, k): 90 (p, k, r) points x 5 repeats
= 450 runs. Noise: noise_rel = 0.42407, the mean of the six matched-noise
families' noise_rel (run_matched_noise.py). Seed per run:
3,000,000 + 1000 p + 10 k + r + rep.

The points are split into N_TASKS SLURM array tasks by estimated cost
(mcpca.estimate_time, greedy longest-first bin packing). The split is
deterministic, so every task computes it on its own and runs only its bin.

Writes results/inbetween/task<i>.csv, one row at a time, skipping rows already
present (keyed by p, k, r, rep), so a task can be resumed.

    python run_inbetween.py --task-id 3                 # one array task
    python run_inbetween.py --all --max-p 600 --reps 1  # smoke test, every point inline
"""
import argparse
import csv
import os
import sys

import numpy as np

from timing import make_tensor, decompose_timed, relative_error

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from mcpca.estimate_time import estimate_time  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "results", "inbetween")
FIELDNAMES = ["p", "k", "r", "noise_rel", "rep", "t_svd", "t_nnls", "t_total", "rel_error", "seed"]

K_VALS = [10, 20, 100, 300, 800]
P_VALS = [250, 550, 1000, 1300, 1800, 2500]
R_VALS = [5, 15, 30, 50]
N_REPEATS = 5
N_TASKS = 20
NOISE_REL = 0.42407


def build_points():
    return [(p, k, r) for k in K_VALS for p in P_VALS for r in R_VALS if r <= min(p, k)]


def assign_bins(points, n_tasks):
    """Greedy longest-processing-time-first bin packing by estimated runtime."""
    costs = [estimate_time(p, k, r)["t_total"] * N_REPEATS for p, k, r in points]
    bins = [[] for _ in range(n_tasks)]
    load = [0.0] * n_tasks
    for idx in np.argsort(costs)[::-1]:
        b = int(np.argmin(load))
        bins[b].append(points[idx])
        load[b] += costs[idx]
    return bins, load


def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                done.add((int(row["p"]), int(row["k"]), int(row["r"]), int(row["rep"])))
    return done


def run_points(points, out_path, reps, noise_rel, max_p=None):
    done = load_done(out_path)
    new_file = not os.path.exists(out_path) or os.path.getsize(out_path) == 0
    with open(out_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if new_file:
            w.writeheader()
            f.flush()
        for p, k, r in points:
            if max_p and p > max_p:
                continue
            for rep in range(reps):
                if (p, k, r, rep) in done:
                    continue
                seed = 3_000_000 + p * 1000 + k * 10 + r + rep
                rng = np.random.default_rng(seed)
                T = make_tensor(p, k, r, rng, noise_rel)
                A, B, t_svd, t_nnls = decompose_timed(T, r)
                err = relative_error(T, A, B)
                w.writerow(dict(p=p, k=k, r=r, noise_rel=noise_rel, rep=rep,
                                t_svd=t_svd, t_nnls=t_nnls, t_total=t_svd + t_nnls,
                                rel_error=err, seed=seed))
                f.flush()
                print(f"p={p:5d} k={k:4d} r={r:3d} rep={rep} "
                      f"t_svd={t_svd:8.3f}s t_nnls={t_nnls:7.3f}s rel_err={err:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task-id", type=int, default=None)
    ap.add_argument("--n-tasks", type=int, default=N_TASKS)
    ap.add_argument("--all", action="store_true", help="ignore the split, run every point inline")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--reps", type=int, default=N_REPEATS)
    ap.add_argument("--max-p", type=int, default=None, help="skip p above this (smoke tests)")
    ap.add_argument("--noise-rel", type=float, default=NOISE_REL)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    points = build_points()
    if args.all:
        out = os.path.join(args.out_dir, "all.csv")
        run_points(points, out, args.reps, args.noise_rel, args.max_p)
    else:
        if args.task_id is None:
            raise SystemExit("pass --task-id <i> (one SLURM array task), or --all")
        bins, load = assign_bins(points, args.n_tasks)
        print(f"task {args.task_id}/{args.n_tasks}: {len(bins[args.task_id])} of {len(points)} points, "
              f"estimated {load[args.task_id] / 60:.1f} min", flush=True)
        out = os.path.join(args.out_dir, f"task{args.task_id}.csv")
        run_points(bins[args.task_id], out, args.reps, args.noise_rel, args.max_p)
    print("Done ->", out)


if __name__ == "__main__":
    main()
