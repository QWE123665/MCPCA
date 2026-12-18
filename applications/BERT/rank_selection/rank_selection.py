"""Robustness-based rank selection for BERT (SI figure "Robustness-based rank selection", panel c).

For each candidate rank r = 2..20, mcpca.run_rank_selection compares, by Ascore:
  - decompositions from 10 random initializations (all 45 pairs),
  - 10 bootstrap decompositions with the decomposition of the original tensor (seed 18),
  - rank-r with rank-(r+5) decompositions from the same seed.
Bootstrap: whole books resampled with replacement, keeping each book's sentences in their contexts.
Input: ../data_generation/human_sentences_final.parquet and human_embeddings_final.npy

usage: python rank_selection.py [--cache-dir DIR]     (writes results/rank_selection.json)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))   # the mcpca package in this repository
import mcpca

HERE = Path(__file__).resolve().parent
RANKS = (2, 20)
N_SEEDS, N_BOOT, GAP, FIXED_SEED = 10, 10, 5, 18


def covs(E, ctx, order):
    return np.stack([np.cov(E[ctx == c], rowvar=False) for c in order], axis=2)


def build_tensors():
    """Covariance tensor of the 12 contexts and N_BOOT tensors from whole books resampled with replacement."""
    d = HERE.parent / 'data_generation'
    df = pd.read_parquet(d / 'human_sentences_final.parquet', columns=['title', 'context'])
    E = np.load(d / 'human_embeddings_final.npy')
    ctx = df['context'].to_numpy()
    order = sorted(set(ctx))
    titles = df['title'].unique()
    rows_of = df.groupby('title').indices
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(N_BOOT):
        rows = np.concatenate([rows_of[t] for t in rng.choice(titles, size=len(titles), replace=True)])
        boots.append(covs(E[rows], ctx[rows], order))
    return covs(E, ctx, order), boots


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache-dir', default=None, help='keep every decomposed A here, to resume or extend the sweep')
    args = ap.parse_args()
    T, boots = build_tensors()
    (HERE / 'results').mkdir(exist_ok=True)
    mcpca.run_rank_selection(T, *RANKS, seeds=N_SEEDS, gap=GAP, fixed_seed=FIXED_SEED, boot_tensors=boots,
                             cache_dir=args.cache_dir, tag='bert', out=HERE / 'results' / 'rank_selection.json', html=True)
