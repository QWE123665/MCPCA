"""Build the 1000-PC primate MTG data used in the paper.

Inputs (in --raw-dir)
  {species}_data.csv    normalized expression, genes x cells, one file per species
                        (human, chimp, gorilla, marmoset, rhesus), written by make_species_csv.R
                        from the Primate MTG data (Jorstad et al. 2023) on the Toronto mirror
                        (https://cocoblast.ccbr.utoronto.ca/files/Primate_MTG_data/)
  useful_genes(S6).csv  gene table (first column: gene symbol). Also in human_monkey.zip in the
                        MCPCA_data Google Drive folder,
                        https://drive.google.com/drive/folders/1aDvzXkTN8XeibHVKSMj-bgmHThXzBGho

Steps
  1. keep genes listed in useful_genes(S6).csv that are present in all five species (sorted),
     and drop genes with missing values in any species
  2. stack the cells of all species and fit one PCA with 1000 components (random_state=418)
  3. split the PC scores back by species and stack the per-species PC covariances

Outputs (data/)
  {species}_1000pc.npy                     cells x 1000 PC scores
  stacked_cov_1000_pc.npy                  1000 x 1000 x 5 covariance tensor (species order above)
  human_monkey_1000pc_species_labels.npy   species names in tensor order

usage: python make_data.py --raw-dir /path/to/folder_with_species_csvs
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SPECIES = ["human", "chimp", "gorilla", "marmoset", "rhesus"]
N_PCS = 1000


def read_species(path, genes):
    """Rows of a genes x cells CSV whose gene is in `genes`, read in chunks."""
    parts = []
    for chunk in pd.read_csv(path, index_col=0, chunksize=2000):
        chunk.index = chunk.index.astype(str)
        parts.append(chunk[chunk.index.isin(genes)])
    return pd.concat(parts)


def main(raw_dir):
    raw_dir = Path(raw_dir)
    useful = set(pd.read_csv(raw_dir / "useful_genes(S6).csv", header=None)[0].astype(str))
    frames = {}
    for sp in SPECIES:
        frames[sp] = read_species(raw_dir / f"{sp}_data.csv", useful)
        print(f"{sp}: {frames[sp].shape[0]} useful genes x {frames[sp].shape[1]} cells")

    genes = sorted(set.intersection(*(set(f.index) for f in frames.values())))
    genes = [g for g in genes if not any(frames[sp].loc[g].isnull().any() for sp in SPECIES)]
    print("genes used:", len(genes))

    stacked = pd.concat([frames[sp].loc[genes] for sp in SPECIES], axis=1)   # genes x cells
    counts = [frames[sp].shape[1] for sp in SPECIES]
    scores = PCA(n_components=N_PCS, random_state=418, svd_solver="auto").fit_transform(stacked.T.values)

    DATA.mkdir(exist_ok=True)
    covs = []
    for sp, block in zip(SPECIES, np.split(scores, np.cumsum(counts)[:-1])):
        np.save(DATA / f"{sp}_1000pc.npy", block)
        covs.append(np.cov(block, rowvar=False))
    np.save(DATA / "stacked_cov_1000_pc.npy", np.stack(covs, axis=2))
    np.save(DATA / "human_monkey_1000pc_species_labels.npy", np.array(SPECIES))
    print("wrote", DATA)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True,
                    help="folder with {species}_data.csv and useful_genes(S6).csv")
    main(ap.parse_args().raw_dir)
