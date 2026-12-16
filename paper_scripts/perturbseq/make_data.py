"""Build the 1000-PC Perturb-seq data used in the paper.

Input
  K562_gwps_raw_singlecell_01.h5ad   Replogle et al. 2022 genome-wide Perturb-seq screen in K562
                                     (raw counts, single cell). Figshare article 20029387, file 35775507:
                                     https://ndownloader.figshare.com/files/35775507
                                     (65,830,941,948 bytes, CC BY 4.0)

Steps
  1. keep cells with UMI_count > 5000 and mitopercent < 0.2
  2. normalize each cell: log(1 + 1000 * x / total counts)
  3. fit PCA with 1000 components (random_state=418) on 500,000 cells sampled with seed 4,
     then project all cells
  4. keep knockdowns (obs['gene']) with more than 250 cells: 1853 contexts
  5. stack the per-knockdown 1000 x 1000 PC covariances, contexts sorted by name

Outputs (data/)
  X_pc.npy                cells x 1000 PC scores, cells of the kept knockdowns only
  X_pc_groups.npy         knockdown label of each row of X_pc.npy
  T_base.npy              1000 x 1000 x 1853 covariance tensor (float32, 7.4 GB)
  context_labels.json     knockdown names in tensor order

Peak memory about 140 GB (the dense count matrix is loaded whole); about 10 minutes on one node. See make_data.sbatch.

usage: python make_data.py --h5ad /path/to/K562_gwps_raw_singlecell_01.h5ad
"""
import argparse
import json
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

UMI_THRESH = 5000
MITO_THRESH = 0.2
MIN_CELLS_PER_CONTEXT = 250
N_PCS = 1000
FIT_SAMPLE_SIZE = 500_000
FIT_SAMPLE_SEED = 4
PCA_RANDOM_STATE = 418


def log(msg, t0):
    print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--h5ad", required=True, help="path to K562_gwps_raw_singlecell_01.h5ad")
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    t0 = time.time()

    adata = ad.read_h5ad(args.h5ad)
    log(f"loaded {adata.shape}", t0)

    qc = ((adata.obs["UMI_count"] > UMI_THRESH) & (adata.obs["mitopercent"] < MITO_THRESH)).values
    genes = adata.obs["gene"].astype(str).values[qc]
    X = np.asarray(adata.X)[qc].astype(np.float32, copy=False)
    del adata
    log(f"QC: {X.shape[0]} cells", t0)

    X = np.log1p(1000.0 * X / X.sum(axis=1, keepdims=True)).astype(np.float32, copy=False)
    log("normalized", t0)

    n_cells = X.shape[0]
    fit_idx = pd.Series(np.arange(n_cells)).sample(min(FIT_SAMPLE_SIZE, n_cells), random_state=FIT_SAMPLE_SEED).values
    pca = PCA(n_components=N_PCS, random_state=PCA_RANDOM_STATE).fit(X[fit_idx])
    log("PCA fit", t0)

    # same as pca.transform(X), computed in float32 to save memory
    components_T = pca.components_.T.astype(np.float32, copy=False)
    X_pc = (X @ components_T - (pca.mean_ @ pca.components_.T).astype(np.float32)).astype(np.float32, copy=False)
    del X
    log("projected all cells", t0)

    counts = pd.Series(genes).value_counts()
    contexts = sorted(counts[counts > MIN_CELLS_PER_CONTEXT].index)
    keep = pd.Series(genes).isin(contexts).values
    X_pc, genes = X_pc[keep], genes[keep]
    log(f"{len(contexts)} knockdowns with > {MIN_CELLS_PER_CONTEXT} cells, {X_pc.shape[0]} cells", t0)

    np.save(DATA / "X_pc.npy", X_pc)
    np.save(DATA / "X_pc_groups.npy", genes.astype(object), allow_pickle=True)

    T_base = np.stack([np.cov(X_pc[genes == g].T) for g in contexts], axis=2).astype(np.float32)
    np.save(DATA / "T_base.npy", T_base)
    with open(DATA / "context_labels.json", "w") as f:
        json.dump(contexts, f)
    log(f"T_base {T_base.shape}", t0)


if __name__ == "__main__":
    main()
