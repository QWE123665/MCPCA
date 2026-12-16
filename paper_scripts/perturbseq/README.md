# Perturb-seq: recovering known gene–gene links

Genome-wide Perturb-seq in K562 cells (Replogle et al. 2022). Each of the 1853 gene knockdowns with more than 250 cells is a context, represented by its cells' scores on 1000 shared PCs. Knockdowns are compared by the cosine distance between their features, and the closest and farthest 5% of pairs are scored against known links from CORUM, SIGNOR, Reactome, GO Biological Process, GWAS Catalog and CellMarker. Concatenating the MCPCA context loadings with the PC means gives higher recall than the means alone for every gene set.

| File | Role |
|---|---|
| `make_data.py` | QC, normalization and 1000-component PCA of the single-cell data; writes `data/` |
| `make_data.sbatch` | Downloads the raw data and runs `make_data.py` on a cluster node |
| `decompose.py` | MCPCA at one rank; writes `results/A_r{rank}.npy` and `results/B_r{rank}.pkl` |
| `decompose.sbatch` | Runs `decompose.py` for ranks 5, 10, …, 50 as a job array |
| `perturbseq.ipynb` | Recall of known links for each feature and gene set; writes `outputs/recall_table.tex` |
| `genesets/SOURCES.md` | Where to download each gene-set file into `genesets/` |

## Data

Raw data: `K562_gwps_raw_singlecell_01.h5ad` (65.8 GB) from [Figshare](https://ndownloader.figshare.com/files/35775507) (article 20029387). `make_data.py` keeps cells with more than 5000 UMIs and less than 20% mitochondrial reads, log-normalizes, fits PCA on 500,000 sampled cells, and keeps knockdowns with more than 250 cells. It needs about 140 GB of memory and takes about 10 minutes.

| File | Content |
|---|---|
| `data/T_base.npy` | 1000 × 1000 × 1853 PC covariance tensor (7.4 GB) |
| `data/context_labels.json` | knockdown order of the tensor |
| `data/X_pc.npy` | 696,004 cells × 1000 PC scores |
| `data/X_pc_groups.npy` | knockdown of each cell in `X_pc.npy` |

The data was built with Python 3.12, scikit-learn 1.9.1, numpy 2.5.3, pandas 3.0.6 and anndata 0.13.4; with these versions `make_data.py` reproduces it exactly.

Gene sets: see [`genesets/SOURCES.md`](genesets/SOURCES.md).

## Run

On a cluster (set `RAW_DIR` and `CONDA_ENV` in `make_data.sbatch` and `CONDA_ENV` in `decompose.sbatch`, with `mcpca` installed; submit from this folder):

```bash
sbatch make_data.sbatch
sbatch decompose.sbatch        # after make_data finishes
```

Then, with `data/`, `results/` and `genesets/` in place:

```bash
jupyter nbconvert --to notebook --execute --inplace perturbseq.ipynb
```

The notebook reads `data/X_pc.npy`, `data/X_pc_groups.npy`, `data/context_labels.json` and the ten `results/B_r{rank}.pkl` files; it does not load `T_base.npy`.

Generated files (`data/`, `results/`, `outputs/`) and the downloaded gene sets are not tracked by git.
