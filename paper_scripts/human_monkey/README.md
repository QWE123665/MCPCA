# Human and monkey MTG: phylogenetic tree recovery

Single-cell expression from the middle temporal gyrus of human, chimp, gorilla, marmoset and rhesus, projected onto 1000 shared PCs. MCPCA context loadings recover the primate phylogeny at every rank from 10 to 30; trees from PC means or PC variances never do, and flattened PC covariances need 34 PCs.

| File | Role |
|---|---|
| `make_species_csv.R` | Downsamples and normalizes the Gillis lab Primate MTG data; writes `{species}_data.csv` |
| `make_data.py` | Gene filtering and 1000-component PCA; writes `data/` |
| `human_monkey.ipynb` | MCPCA at rank 24, tree disagreement across ranks 2–30 and across 2–1000 PCs for the baselines |
| `make_figures.py` | Supplementary figure 4, panels A–F |

## Data

Raw data: `{species}_SCT_UMI_expression_matrix.RDS`, SCTransform-normalized snRNA-seq of the primate middle temporal gyrus (Jorstad et al. 2023), from the [Gillis lab share](https://labshare.cshl.edu/shares/gillislab/resource/Primate_MTG_coexp/Great_Ape_Data/), or as `{species}_MTG_data.rds` from the [Toronto mirror](https://cocoblast.ccbr.utoronto.ca/files/Primate_MTG_data/) (rename to the pattern above). `useful_genes(S6).csv` is in `human_monkey.zip` in the [MCPCA_data Google Drive folder](https://drive.google.com/drive/folders/1aDvzXkTN8XeibHVKSMj-bgmHThXzBGho).

## Run

```bash
Rscript make_species_csv.R /path/to/rds_folder /path/to/raw_folder
python make_data.py --raw-dir /path/to/raw_folder        # raw_folder also holds useful_genes(S6).csv
jupyter nbconvert --to notebook --execute --inplace human_monkey.ipynb
python make_figures.py
```

Generated files (`data/`, `results/`, `outputs/`) are not tracked by git.
