"""Robustness-based rank selection for TCGA (SI figure "Robustness-based rank selection", panel b).

For each candidate rank r = 20..49, mcpca.run_rank_selection compares, by Ascore:
  - decompositions from 10 random initializations (all 45 pairs),
  - 10 bootstrap decompositions with the decomposition of the original tensor (seed 18),
  - rank-r with rank-(r+5) decompositions from the same seed.
Bootstrap: tumors resampled with replacement within each of the 30 cancer types.
Input: ../data/X_pc.npy and X_pc_groups.npy (from ../make_data.py)

usage: python rank_selection.py [--cache-dir DIR]     (writes results/rank_selection.json)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))   # the mcpca package in this repository
import mcpca

HERE = Path(__file__).resolve().parent
RANKS = (20, 49)
N_SEEDS, N_BOOT, GAP, FIXED_SEED = 10, 10, 5, 18


def build_tensors():
    """Covariance tensor of the 30 cancer types and N_BOOT tensors from tumors resampled within each type."""
    X = np.load(HERE.parent / 'data' / 'X_pc.npy')
    groups = np.load(HERE.parent / 'data' / 'X_pc_groups.npy', allow_pickle=True)
    order = sorted(set(groups))
    idx = {g: np.where(groups == g)[0] for g in order}
    T = np.stack([np.cov(X[idx[g]], rowvar=False) for g in order], axis=2)
    rng = np.random.default_rng(0)
    boots = [np.stack([np.cov(X[rng.choice(idx[g], size=len(idx[g]), replace=True)], rowvar=False)
                       for g in order], axis=2) for _ in range(N_BOOT)]
    return T, boots


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache-dir', default=None, help='keep every decomposed A here, to resume or extend the sweep')
    args = ap.parse_args()
    T, boots = build_tensors()
    (HERE / 'results').mkdir(exist_ok=True)
    mcpca.run_rank_selection(T, *RANKS, seeds=N_SEEDS, gap=GAP, fixed_seed=FIXED_SEED, boot_tensors=boots,
                             cache_dir=args.cache_dir, tag='tcga', out=HERE / 'results' / 'rank_selection.json', html=True)
