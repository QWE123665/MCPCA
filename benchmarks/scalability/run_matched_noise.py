"""
Matched-noise synthetic timing: does the p*k*r^2 scaling of the decomposition
(spm_21sym + NNLS) hold at the noise level of real data?

Six families, each built on an anchor shape (p0, k, r0). Each family's noise
level `noise_rel` is calibrated so that the decomposition's reconstruction
error on the anchor shape equals `target_err` (see --recalibrate). Each family
is extended to six values of p (0.25x to 2.5x p0) at the same k, the same
noise and the same r/p ratio, r = max(2, round(p * r0 / p0)). 5 repeats per
(family, p): 180 runs.

In this noise model noise_rel maps almost 1:1 onto the reconstruction error,
except for the `luca` family: its target error (0.77) lies past the point
where the error saturates, so its noise_rel is the largest value tried
(error ~0.71). The `perturbseq` family's calibration uses a looser tolerance
and a single repeat, since every bisection step at k=1364 is expensive.

Tensors come from timing.make_tensor with seed 2,000,000 + 10 * (index of p) +
rep (the same seeds in every family).
Timing uses the default (multi-threaded) BLAS; set OMP_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1 for single-thread numbers.

Writes results/matched_noise/<family>.csv, one row at a time, skipping rows
already present (keyed by family, p, rep), so a run can be resumed.

    python run_matched_noise.py                          # all families
    python run_matched_noise.py --families mnist tcga    # some families
    python run_matched_noise.py --recalibrate            # re-derive noise_rel first
    python run_matched_noise.py --max-p 300 --reps 1 --out-dir /tmp/smoke   # smoke test
"""
import argparse
import csv
import json
import os

import numpy as np

from timing import make_tensor, decompose_timed, relative_error

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "results", "matched_noise")
CAL_PATH = os.path.join(HERE, "results", "matched_noise_calibration.json")
N_REPEATS = 5

# name: anchor shape (p0, k, r0), target reconstruction error, calibrated
# noise_rel and the six p values.
FAMILIES = {
    "mnist":      dict(p0=784,  k=3,    r0=18, target_err=0.05364, noise_rel=0.0542,
                       ps=[196, 431, 784, 1019, 1411, 1960]),
    "hm":         dict(p0=1000, k=5,    r0=24, target_err=0.28536, noise_rel=0.3051,
                       ps=[250, 550, 1000, 1300, 1800, 2500]),
    "tcga":       dict(p0=1000, k=30,   r0=32, target_err=0.05319, noise_rel=0.0542,
                       ps=[250, 550, 1000, 1300, 1800, 2500]),
    "luca":       dict(p0=1000, k=53,   r0=5,  target_err=0.77009, noise_rel=0.9983,
                       ps=[250, 550, 1000, 1300, 1800, 2500]),
    "perturbseq": dict(p0=1000, k=1364, r0=15, target_err=0.63973, noise_rel=0.6628,
                       ps=[250, 550, 1000, 1300, 1800, 2500]),
    "bert":       dict(p0=768,  k=12,   r0=10, target_err=0.42830, noise_rel=0.4698,
                       ps=[192, 422, 768, 998, 1382, 1920]),
}
CALIBRATE_OPTIONS = {"perturbseq": dict(n_rep=1, tol=0.10, max_iter=6)}
FIELDNAMES = ["family", "p", "k", "r", "noise_rel", "rep",
              "t_svd", "t_nnls", "t_decompose", "rel_error", "seed"]


def rank_for(fam, p):
    return max(2, round(p * fam["r0"] / fam["p0"]))


def run_once(p, k, r, noise_rel, seed):
    rng = np.random.default_rng(seed)
    T = make_tensor(p, k, r, rng, noise_rel)
    A, B, t_svd, t_nnls = decompose_timed(T, r)
    return t_svd, t_nnls, relative_error(T, A, B)


def calibrate(name, n_rep=3, tol=0.02, lo=1e-3, hi=1.0, max_iter=12):
    """Bisect log(noise_rel) on the anchor shape until the mean reconstruction
    error is within tol (relative) of target_err. If the target is unreachable
    (the error saturates below it) the largest noise tried is returned."""
    fam = FAMILIES[name]
    p, k, r = fam["p0"], fam["k"], fam["r0"]

    def err(noise):
        return np.mean([run_once(p, k, r, noise, 9_000_000 + i)[2] for i in range(n_rep)])

    for _ in range(max_iter):
        mid = np.sqrt(lo * hi)
        e = err(mid)
        if abs(e - fam["target_err"]) <= tol * fam["target_err"]:
            return mid, e
        lo, hi = (mid, hi) if e < fam["target_err"] else (lo, mid)
    return mid, e


def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                done.add((int(row["p"]), int(row["rep"])))
    return done


def run_family(name, noise_rel, out_path, reps, max_p):
    fam = FAMILIES[name]
    done = load_done(out_path)
    new_file = not os.path.exists(out_path)
    with open(out_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if new_file:
            w.writeheader()
        for pi, p in enumerate(fam["ps"]):
            if max_p and p > max_p:
                continue
            r = rank_for(fam, p)
            for rep in range(reps):
                if (p, rep) in done:
                    continue
                seed = 2_000_000 + 10 * pi + rep
                t_svd, t_nnls, err = run_once(p, fam["k"], r, noise_rel, seed)
                w.writerow(dict(family=name, p=p, k=fam["k"], r=r, noise_rel=noise_rel,
                                rep=rep, t_svd=t_svd, t_nnls=t_nnls,
                                t_decompose=t_svd + t_nnls, rel_error=err, seed=seed))
                f.flush()
                print(f"{name:10s} p={p:5d} k={fam['k']:4d} r={r:3d} rep={rep} "
                      f"t_svd={t_svd:8.3f}s t_nnls={t_nnls:7.3f}s rel_err={err:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--families", nargs="+", default=list(FAMILIES), choices=list(FAMILIES))
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--reps", type=int, default=N_REPEATS)
    ap.add_argument("--max-p", type=int, default=None, help="skip p above this (smoke tests)")
    ap.add_argument("--recalibrate", action="store_true",
                    help="re-derive noise_rel for these families, write it to "
                         "results/matched_noise_calibration.json and use it for the run")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    noise = {n: FAMILIES[n]["noise_rel"] for n in args.families}
    if args.recalibrate:
        cal = {}
        for n in args.families:
            noise[n], e = calibrate(n, **CALIBRATE_OPTIONS.get(n, {}))
            cal[n] = dict(noise_rel=noise[n], rel_error=e, target_err=FAMILIES[n]["target_err"])
            print(f"calibrated {n}: noise_rel={noise[n]:.4f} -> rel_error={e:.4f} "
                  f"(target {FAMILIES[n]['target_err']})", flush=True)
        os.makedirs(os.path.dirname(CAL_PATH), exist_ok=True)
        with open(CAL_PATH, "w") as f:
            json.dump(cal, f, indent=2)

    for name in args.families:
        run_family(name, noise[name],
                   os.path.join(args.out_dir, f"{name}.csv"), args.reps, args.max_p)
    print("Done ->", args.out_dir)


if __name__ == "__main__":
    main()
