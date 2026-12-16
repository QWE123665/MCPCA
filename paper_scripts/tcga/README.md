# TCGA pan-cancer (Figure 3, Supplementary Figures SI-3 and SI-7B, Supplementary Tables S2 and S3)

MCPCA of 10,509 primary tumors from 30 cancer types in The Cancer Genome Atlas. Expression of
20,531 genes is reduced to 1000 PCs, and one PC-by-PC covariance matrix per cancer type gives a
1000 x 1000 x 30 tensor. The rank-32 decomposition is ordered into broad, shared and
organ-specific MCPCs. MCPC13 is studied for survival in pancreatic adenocarcinoma (PAAD), lung
adenocarcinoma (LUAD) and head and neck squamous cell carcinoma (HNSC).

## Data

`make_data.py` reads three files from the UCSC Xena TCGA Pan-Cancer Atlas hub (URLs in the
script): the batch-corrected expression matrix, the phenotype table and the TCGA-CDR survival
table. Put them, unzipped, in `data/raw/`. `make_data.sbatch` downloads them and runs
`make_data.py` on the cluster (the PCA needs about 16 GB of RAM).

Cancer types with more than 50 samples are kept, and only primary tumors. 892 of the selected
tumors (mostly glioblastoma and ovarian cancer) have no profile in the expression matrix; they
enter the PCA and the covariance tensor as all-zero profiles.

## Steps

1. `python make_data.py` (or `sbatch make_data.sbatch`) writes `data/`: the tensor `T.npy`,
   the PC scores `X_pc.npy` with their cancer types and sample ids, the PCA loadings, and the
   expression of the PAAD, LUAD and HNSC tumors used in `survival/`.
2. `tcga.ipynb` fits the rank-32 decomposition (about 7 minutes) and writes `results/A.npy`,
   `B.pkl`, `factor_order.csv`, `gene_loadings.pkl` and `sample_scores.pkl`. The rank comes
   from `../rank_selection`.
3. `enrichment/run_gsea.py` runs Enrichr on the 200 highest and lowest genes of every MCPC
   (about 30 minutes, uses the Enrichr web service). `enrichment/filter_significant_genesets.py`
   keeps FDR < 0.001 and writes `results/enrichment/significant_genesets.csv` (Table S2).
4. `interpret_mcpc/` labels each MCPC pole from its significant gene sets with three LLMs
   (Claude Sonnet, Claude Haiku, Codex), using the prompt and parser code of GSAI
   (`gsai_src/`, MIT license, see `gsai_src/PROVENANCE.md`):
   - `build_gsai_input.py` writes one term list per pole (`gsai_input_terms.csv`).
   - `claude/build_prompts.py` builds `claude/prompts.json`. The models' answers are saved as
     `claude/responses.json` (Sonnet), `claude/responses_haiku.json` (Haiku) and
     `codex/responses_codex.json` (Codex; instructions in `codex/CODEX_INSTRUCTIONS.md`).
   - `claude/finalize_results.py`, `claude/finalize_results_haiku.py` and
     `codex/finalize_results_codex.py` parse the answers into label tables.
   - `consensus/merge_labels.py` merges them and `consensus/synthesize_consensus.py` records
     the consensus label of each pole (Table S3).

   Prompts, answers and label tables are not in git.
5. `survival/survival.py` defines the survival cohort (178 PAAD, 506 LUAD, 519 HNSC patients),
   fits cancer-specific PCAs, and runs the univariate Cox models, the cosine comparison and the
   likelihood-ratio tests. `survival/permutation.py` computes the permutation p-values of the
   median-split log-rank test. Both write to `results/survival/`; together they take about a minute.
6. `coarse/coarse.ipynb` pools the 30 cancer types into 10 organ-level groups, fits a rank-10
   decomposition and compares it with the 32 MCPCs (`results/coarse/`).
7. `python make_figures.py` draws the panels into `outputs/`.

## Figures

| Panel | Output | Source |
| --- | --- | --- |
| Fig. 3A | schematic | `../cov_cartoon_mockups` |
| Fig. 3B | `fig3B_context_loadings` | `results/B.pkl` |
| Fig. 3C | `fig3C_MCPC13_violin` | `results/sample_scores.pkl` |
| Fig. 3D | `fig3D_KM_median_split` | `results/survival/cohort.csv`, `cox_univariate.csv`, `logrank_median_permutation.csv` |
| Fig. 3E | `fig3E_cosine` | `results/survival/cosine_MCPC13_vs_PCs.csv` |
| Fig. 3F | `fig3F_max_p` | `results/survival/max_p_by_basis.csv`, `fdr_cutoff.txt` |
| Fig. 3G | `fig3G_conditional` | `results/survival/MCPC13_conditional.csv` |
| Fig. SI-3 | `figSI3_mcpc_labels` | `results/B.pkl`, consensus labels |
| Fig. SI-7B | `figSI7B_coarse` | `results/coarse/` |

In the paper, panels 3B, 3D-G and SI-7B are drawn as native PowerPoint shapes from the same
values. The survival statistics quoted in the text (only MCPC13 passes Holm correction across the
32 MCPCs in PAAD; cosine similarities 0.043 and 0.017) are in `results/survival/mcpc_cox_PAAD.csv`
and `cosine_MCPC13_vs_PCs.csv`. The between-type variance shares in Section SI-7.1.2 are in
`results/coarse/mean_spread.csv`.
