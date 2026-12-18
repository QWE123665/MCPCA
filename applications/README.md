# Applications

Code for the real-data analyses in the paper. Each experiment is its own folder with a README that
says which figure panels and tables it makes, where its data comes from and how to run it.

| Folder | Paper | Data |
|---|---|---|
| [`toy_example/`](toy_example) | Figure 1 | simulated in the notebook |
| [`MNIST/`](MNIST) | Figure 2E–G, Supplementary Figure S2 | `MNIST.zip` (Drive), or `make_data.py` |
| [`TCGA/`](TCGA) | Figure 3, Supplementary Figures S3 and S7B, Tables S2–S3 | UCSC Xena, via `make_data.py` |
| [`LuCA/`](LuCA) | Figure 4, Tables S4–S5 | LuCA extended atlas (CELLxGENE), via `make_data.py` |
| [`BERT/`](BERT) | Figure 5C–I, Tables S6–S7 | `BERT.zip` (Drive) |
| [`Human_monkey/`](Human_monkey) | Supplementary Figure S4A–F | `human_monkey.zip` (Drive), or `make_species_csv.R` + `make_data.py` |
| [`Perturb-seq/`](Perturb-seq) | Supplementary Figure S4G | Replogle et al. 2022 (Figshare), via `make_data.py` |
| [`NNLS_loadings/`](NNLS_loadings) | Table S1 | the cached tensors and fits of the folders above |
| `*/rank_selection/` (MNIST, TCGA, BERT) | Supplementary Figure S1 | the experiment's own `data/` |

`make_supplementary_tables.py` builds `../Supplementary_Tables.xlsx` (Tables S2–S7) from the
TCGA, LuCA and BERT results. `cov_cartoon_mockups/` draws the covariance-stack cartoons used in
the figure schematics.

## Setup

Install the package from the repository root:

```bash
pip install -e .
```

The analyses call `mcpca.fit_tensor` (or `fit_covariance`) on a p × p × k covariance tensor, and
`mcpca.cov_tensor` to build that tensor from per-context data. Some experiments also need R,
MATLAB or the Enrichr web service; their READMEs say so.

## Conventions

- `data/`, `results/` and `outputs/` are not in git. The processed data for MNIST, BERT and
  human–monkey is in the [MCPCA_data Google Drive folder](https://drive.google.com/drive/folders/1aDvzXkTN8XeibHVKSMj-bgmHThXzBGho);
  the other experiments rebuild `data/` from public raw data with `make_data.py`.
- Steps that need more memory than a laptop come with `.sbatch` files for a SLURM cluster: the
  TCGA and Perturb-seq data builds, the Perturb-seq decompositions, rank selection and the
  Perturb-seq entry of `NNLS_loadings`. The human–monkey R step also needs a large-memory machine.
- Executed notebooks are kept in git with their outputs; `make_figures.py` scripts, where present,
  draw the final panels into `outputs/`.
