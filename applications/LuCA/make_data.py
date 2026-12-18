"""Build the LuCA 1000-PC data used by luca.ipynb.

Input
-----
data/luca.h5ad: the LuCA extended atlas from CELLxGENE (dataset version
5b319723-5f04-40b9-b044-1683e8a913e5, 1,283,972 cells),
https://datasets.cellxgene.cziscience.com/5b319723-5f04-40b9-b044-1683e8a913e5.h5ad. The core atlas gives
fewer donors and is not the dataset used in the paper.

Steps
-----
1. Keep donors with more than 200 'Cancer cells' (ann_fine), then their lung
   adenocarcinoma cancer cells and the non-mitochondrial genes:
   37,945 cells x 17,764 genes from 53 donors.
2. PCA to 1000 components (scikit-learn, random_state=0) on those cells.
3. Keep the 39 donors with no cells sampled from a metastasis (25,316 cells)
   and stack one covariance matrix of the PC scores per donor.

Output (data/)
--------------
X_pc_1000.npy            PC scores, cells x 1000 (all 53 donors)
X_pc_1000_groups.npy     donor of each cell
X_pc_1000_cell_ids.npy   cell id of each row
pca_components_1000.npy  PCA components, 1000 x genes (float32)
T_luca.npy               covariance tensor, 1000 x 1000 x 39
T_luca_donors.npy        donor of each tensor slice

Needs about 6 GB of RAM: only the selected rows of the sparse matrix are read
(~0.5 GB), and the PCA runs on a dense float32 copy (~2.7 GB).

Usage: python make_data.py   (from this folder)
"""
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem, sparse_dataset
from sklearn.decomposition import PCA

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
H5AD = DATA / 'luca.h5ad'
N_PC = 1000
PCA_SEED = 0
CELL_TYPE, DISEASE, MIN_CELLS = 'Cancer cells', 'lung adenocarcinoma', 200


def main():
    with h5py.File(H5AD, 'r') as f:
        obs, var = read_elem(f['obs']), read_elem(f['var'])

    # 1. cell and gene selection
    counts = pd.crosstab(obs['donor_id'], obs['ann_fine'])
    good_donors = counts.index[counts[CELL_TYPE] > MIN_CELLS]
    is_selected = (obs['donor_id'].isin(good_donors) & (obs['ann_fine'] == CELL_TYPE)
                   & (obs['disease'] == DISEASE)).values
    rows = np.flatnonzero(is_selected)
    gene_mask = (var['mito'] == False).values  # noqa: E712 (pandas boolean column)
    with h5py.File(H5AD, 'r') as f:
        x_sub = sparse_dataset(f['X'])[rows][:, gene_mask].tocsr()
    cell_ids = np.asarray(obs.index[rows]).astype(str)
    donor = obs['donor_id'].astype(str).iloc[rows].to_numpy()
    print('cells x genes:', x_sub.shape, '| donors:', len(np.unique(donor)), flush=True)

    # 2. PCA
    pca = PCA(n_components=N_PC, random_state=PCA_SEED, copy=False)
    scores = pca.fit_transform(x_sub.toarray())
    np.save(DATA / 'X_pc_1000.npy', scores)
    np.save(DATA / 'X_pc_1000_groups.npy', donor)
    np.save(DATA / 'X_pc_1000_cell_ids.npy', cell_ids)
    np.save(DATA / 'pca_components_1000.npy', np.asarray(pca.components_, dtype=np.float32))

    # 3. donors without metastasis-site samples (any cell type) -> covariance tensor
    mets = (obs.groupby('donor_id', observed=True)['origin']
            .apply(lambda s: (s == 'tumor_metastasis').mean()))
    donors = [d for d in np.unique(donor) if mets.get(d, 0) == 0]
    T = np.stack([np.cov(scores[donor == d].T) for d in donors], axis=2)
    np.save(DATA / 'T_luca.npy', T)
    np.save(DATA / 'T_luca_donors.npy', np.array(donors))
    print('tensor:', T.shape, '| cells:', int(np.isin(donor, donors).sum()))


if __name__ == '__main__':
    main()
