"""Three ways to get the context loadings B for the same components A, on each paper dataset:

  MSPM           B returned by spm_21sym itself (power-iteration scalings, no refit)
  Least squares  unconstrained least-squares fit of the tensor on A
  NNLS           non-negative least squares on A (what fit_tensor returns)

A is the decomposition each experiment's notebook uses (same tensor, rank and seed), so the
NNLS row is the fit reported in the paper. For each method the script reports the relative
reconstruction error ||T - sum_j a_j a_j^T b_ij||_F / ||T||_F and the share of entries of B
that are negative.

Usage:
    python compare_B_methods.py                  # all datasets
    python compare_B_methods.py tcga luca        # a subset; rows for other datasets are kept
    python compare_B_methods.py --tables-only    # rewrite the tables from the saved results
Writes results/B_method_comparison.csv and outputs/B_method_comparison.{md,tex}.
Perturb-seq by default reuses the saved rank-15 decomposition (../Perturb-seq/results/A_r15.npy,
from its decompose.py) and streams its 7.4 GB tensor from disk, so it has no MSPM row. With
--rerun-saved it decomposes again in memory (about 12 GB at peak; run it on the cluster with
compare_B_methods.sbatch) to get the MSPM row, and checks that the new A matches the saved one.
The saved decomposition files are only read, never written.
"""
import sys
import time
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

HERE = Path(__file__).resolve().parent
PS = HERE.parent
sys.path.insert(0, str(PS.parent / 'src'))
import mcpca
from mcpca._spm import spm_21sym

RESULTS = HERE / 'results' / 'B_method_comparison.csv'
OUTPUTS = HERE / 'outputs'


def tcga():
    return np.load(PS / 'TCGA/data/T.npy')


def luca():
    return np.load(PS / 'LuCA/data/T_luca.npy')


def human_monkey():
    return np.load(PS / 'Human_monkey/data/stacked_cov_1000_pc.npy')


def bert():
    d = PS / 'BERT/data_generation'
    labels = pd.read_parquet(d / 'human_sentences_final.parquet')
    E = np.load(d / 'human_embeddings_final.npy')
    contexts = sorted(labels['context'].unique())
    return np.stack([np.cov(E[labels.index[labels['context'] == c]].T) for c in contexts], axis=2)


def mnist():
    d = PS / 'MNIST/data'
    return mcpca.cov_tensor([np.load(d / f'{c}.npy').reshape(-1, 784)
                             for c in ['background', 'foreground_0_2', 'foreground_1_2']])


def perturbseq():
    return np.load(PS / 'Perturb-seq/data/T_base.npy', mmap_mode='r')


# datasets whose A is reused from the experiment's saved decomposition instead of recomputed
SAVED_A = {'perturbseq': PS / 'Perturb-seq/results/A_r15.npy'}

# name -> (table label, tensor loader, rank, seed), as in each experiment's notebook / script
DATASETS = {
    'mnist':        ('MNIST',        mnist,        18, 0),
    'tcga':         ('TCGA',         tcga,         32, 0),
    'luca':         ('LUCA',         luca,         12, 0),
    'human_monkey': ('Human–monkey', human_monkey, 24, 0),
    'perturbseq':   ('Perturb-seq',  perturbseq,   15, 0),
    'bert':         ('BERT',         bert,         10, 18),
}
METHODS = ['MSPM', 'Least squares', 'NNLS']


def gram_stats(T, A):
    """C[i] = diag(A^T T_i A), sq[i] = ||T_i||_F^2 and G = (A^T A)^2 (elementwise): everything the
    least-squares problems and the reconstruction error need, without forming the model tensor."""
    k, r = T.shape[2], A.shape[1]
    if isinstance(T, np.memmap):      # stream contiguous slabs T[a] (p x k) instead of strided T[:, :, i]
        C, sq = np.zeros((k, r)), np.zeros(k)
        for a in range(T.shape[0]):
            S = np.asarray(T[a], dtype=np.float64)          # S[b, i] = T[a, b, i]
            C += (A.T @ S).T * A[a]
            sq += np.einsum('bi,bi->i', S, S)
        return C, sq, (A.T @ A) ** 2
    C, sq = np.empty((k, r)), np.empty(k)
    for i in range(k):
        Ti = T[:, :, i]
        C[i] = np.einsum('ij,ij->j', Ti @ A, A)
        sq[i] = np.sum(Ti * Ti)
    return C, sq, (A.T @ A) ** 2


def rel_error(B, C, sq, G):
    resid = sq - 2 * np.sum(B * C, axis=1) + np.einsum('ij,jk,ik->i', B, G, B)
    return float(np.sqrt(max(resid.sum(), 0) / sq.sum()))


def least_squares_B(C, G):
    return np.linalg.solve(G, C.T).T


def nnls_B(C, G):
    """min_b ||T_i - sum_j b_j a_j a_j^T||^2 = b^T G b - 2 C_i^T b + const, solved as
    min_b ||L^T b - L^{-1} C_i|| with G = L L^T."""
    r = G.shape[0]
    L = np.linalg.cholesky(G + 1e-10 * np.trace(G) / r * np.eye(r))
    return np.array([nnls(L.T, np.linalg.solve(L, c))[0] for c in C])


def run(name, rerun_saved=False):
    label, load, rank, seed = DATASETS[name]
    t0 = time.time()
    T = load()
    if rerun_saved and isinstance(T, np.memmap):
        T = np.array(T)                             # spm_21sym needs the tensor in memory
    p, _, k = T.shape
    print(f'[{name}] T={T.shape} rank={rank} seed={seed} (loaded in {time.time() - t0:.0f}s)', flush=True)
    if name in SAVED_A and not rerun_saved:
        A, B_mspm = np.load(SAVED_A[name]).astype(np.float64), None
        assert A.shape == (p, rank), A.shape
    else:
        np.random.seed(seed)
        A, B_mspm = spm_21sym(T, rank)              # the A that fit_tensor returns for this seed
        if name in SAVED_A:
            A_saved = np.load(SAVED_A[name])
            print(f'  max |A - saved A| = {np.abs(A - A_saved).max():.3g}', flush=True)
    C, sq, G = gram_stats(T, A)
    rows = []
    for method, B in zip(METHODS, [B_mspm, least_squares_B(C, G), nnls_B(C, G)]):
        if B is None:
            continue
        rows.append(dict(dataset=label, p=p, k=k, rank=rank, seed=seed, method=method,
                         rel_error=rel_error(B, C, sq, G), pct_negative=100 * np.mean(B < 0)))
    print(pd.DataFrame(rows)[['method', 'rel_error', 'pct_negative']].to_string(index=False), flush=True)
    return rows


def write_tables(df):
    order = [DATASETS[n][0] for n in DATASETS if DATASETS[n][0] in set(df['dataset'])]
    wide = df.pivot(index='dataset', columns='method', values=['rel_error', 'pct_negative']).loc[order]
    def fmt(m, ds):
        if pd.isna(wide.loc[ds, ('rel_error', m)]):
            return '--', '--'
        neg = wide.loc[ds, ('pct_negative', m)]
        return f"{wide.loc[ds, ('rel_error', m)]:.4f}", ('0' if neg == 0 else f'{neg:.1f}')

    md = ['| Dataset | ' + ' | '.join(f'{m} error | {m} % neg' for m in METHODS) + ' |',
          '|---' * (1 + 2 * len(METHODS)) + '|']
    tex = [r'\begin{tabular}{l' + 'cc' * len(METHODS) + '}', r'\toprule',
           ' & ' + ' & '.join(rf'\multicolumn{{2}}{{c}}{{{m}}}' for m in METHODS) + r' \\',
           ''.join(rf'\cmidrule(lr){{{2 + 2 * j}-{3 + 2 * j}}}' for j in range(len(METHODS))),
           'Dataset & ' + ' & '.join(r'Error & \% neg' for _ in METHODS) + r' \\', r'\midrule']
    for ds in order:
        cells = [c for m in METHODS for c in fmt(m, ds)]
        md.append(f'| {ds} | ' + ' | '.join(cells) + ' |')
        tex.append(ds.replace('–', '--') + ' & ' + ' & '.join(cells) + r' \\')
    tex += [r'\bottomrule', r'\end{tabular}']
    md += ['', 'Error = relative Frobenius reconstruction error ||T - sum_j a_j a_j^T b_ij||_F / ||T||_F, '
               'same A for all three methods. % neg = share of entries of B that are negative.']
    OUTPUTS.mkdir(exist_ok=True)
    (OUTPUTS / 'B_method_comparison.md').write_text('\n'.join(md) + '\n')
    (OUTPUTS / 'B_method_comparison.tex').write_text('\n'.join(tex) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('datasets', nargs='*', metavar='DATASET', help=f'any of: {", ".join(DATASETS)} (default: all)')
    ap.add_argument('--tables-only', action='store_true', help='only rewrite the tables from ' + str(RESULTS.relative_to(HERE)))
    ap.add_argument('--rerun-saved', action='store_true',
                    help='decompose again instead of reusing the saved A (gives the MSPM row): ' + ', '.join(SAVED_A))
    args = ap.parse_args()
    if args.tables_only:
        write_tables(pd.read_csv(RESULTS))
        sys.exit()
    names = args.datasets or list(DATASETS)
    if args.rerun_saved and not set(names) & set(SAVED_A):
        ap.error('--rerun-saved only applies to ' + ', '.join(SAVED_A))
    for n in names:
        if n not in DATASETS:
            ap.error(f'unknown dataset {n!r}')

    old = pd.read_csv(RESULTS) if RESULTS.exists() else pd.DataFrame(columns=['dataset'])
    new = pd.DataFrame([row for n in names for row in run(n, args.rerun_saved)])
    df = pd.concat([old[~old['dataset'].isin(new['dataset'])], new], ignore_index=True)
    RESULTS.parent.mkdir(exist_ok=True)
    df.to_csv(RESULTS, index=False)
    write_tables(df)
