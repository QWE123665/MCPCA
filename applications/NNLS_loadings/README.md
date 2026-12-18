# Non-negative context loadings: MSPM vs least squares vs NNLS

For each paper dataset, the same MCPCA components A are combined with three choices of context
loadings B:

- **MSPM**: the loadings returned by `spm_21sym` itself (power-iteration scalings, no refit);
- **Least squares**: an unconstrained least-squares fit of the covariance tensor on A;
- **NNLS**: a non-negative least-squares fit on A, which is what `mcpca.fit_tensor` returns.

For each, the table reports the relative reconstruction error
‖T − Σ_j a_j a_jᵀ b_ij‖_F / ‖T‖_F and the share of entries of B that are negative. NNLS forbids
negative loadings at almost no cost in reconstruction error.

A is the decomposition used by each experiment (same tensor, rank and seed):

| Dataset | Tensor | Rank | Seed |
|---|---|---|---|
| TCGA | `../TCGA/data/T.npy` | 32 | 0 |
| LuCA | `../LuCA/data/T_luca.npy` | 12 | 0 |
| Human–monkey | `../Human_monkey/data/stacked_cov_1000_pc.npy` | 24 | 0 |
| BERT | built from `../BERT/data_generation/` as in `bert.ipynb` | 10 | 18 |
| MNIST | built from `../MNIST/data/` as in `mnist_mcpca_rank18.ipynb` | 18 | 0 |
| Perturb-seq | `../Perturb-seq/data/T_base.npy`, with A from `../Perturb-seq/results/A_r15.npy` | 15 | 0 |

Each experiment's `make_data.py` (or its README) describes how to obtain these inputs.
By default Perturb-seq reuses the saved rank-15 decomposition from its `decompose.py` instead of
decomposing its 7.4 GB tensor again (the tensor is streamed from disk), which gives every entry but
MSPM. `--rerun-saved` decomposes it again (about 12 GB of memory at peak, so on the cluster) for the MSPM
entry and checks that the new A matches the saved one; the saved files are only read.

| File | Role |
|---|---|
| `compare_B_methods.py` | Computes the comparison; writes `results/B_method_comparison.csv` and the table as `outputs/B_method_comparison.md` and `.tex` |
| `compare_B_methods.sbatch` | Runs `compare_B_methods.py perturbseq --rerun-saved` on a cluster node |

```bash
python compare_B_methods.py            # all six datasets, a few minutes
python compare_B_methods.py tcga       # one dataset; the other rows are kept
python compare_B_methods.py --tables-only
sbatch compare_B_methods.sbatch        # on the cluster: Perturb-seq MSPM entry
```
