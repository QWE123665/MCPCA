"""Robustness-based rank selection for MNIST (SI figure "Robustness-based rank selection", panel a).

For each candidate rank r = 5..30, mcpca.run_rank_selection compares, by Ascore:
  - decompositions from 10 random initializations (all 45 pairs),
  - 10 bootstrap decompositions with the decomposition of the original tensor (seed 18),
  - rank-r with rank-(r+5) decompositions from the same seed.
Bootstrap: images resampled with replacement within each of the 3 contexts.
Input: ../data/{background,foreground_0_2,foreground_1_2}.npy (from ../make_data.py)

usage: python rank_selection.py [--cache-dir DIR]     (writes results/rank_selection.json)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))   # the mcpca package in this repository
import mcpca

HERE = Path(__file__).resolve().parent
RANKS = (5, 30)
N_SEEDS, N_BOOT, GAP, FIXED_SEED = 10, 10, 5, 18


def build_tensors():
    """Covariance tensor of the 3 contexts and N_BOOT tensors from images resampled within each context."""
    groups = [np.load(HERE.parent / 'data' / f'{name}.npy').reshape(-1, 28 * 28)
              for name in ('background', 'foreground_0_2', 'foreground_1_2')]
    rng = np.random.default_rng(0)
    boots = [mcpca.cov_tensor([g[rng.integers(0, len(g), size=len(g))] for g in groups]) for _ in range(N_BOOT)]
    return mcpca.cov_tensor(groups), boots


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache-dir', default=None, help='keep every decomposed A here, to resume or extend the sweep')
    args = ap.parse_args()
    T, boots = build_tensors()
    (HERE / 'results').mkdir(exist_ok=True)
    mcpca.run_rank_selection(T, *RANKS, seeds=N_SEEDS, gap=GAP, fixed_seed=FIXED_SEED, boot_tensors=boots,
                             cache_dir=args.cache_dir, tag='mnist', out=HERE / 'results' / 'rank_selection.json', html=True)
