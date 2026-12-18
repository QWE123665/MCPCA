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
   from `rank_selection/` (robustness-based rank selection, SI figure panel b). It then runs the survival scripts (step 5) and draws Figure 3B-G
   and Supplementary Figure SI-3 into `outputs/`. SI-3 needs the consensus labels of step 4.
3. `enrichment/run_gsea.py` runs Enrichr on the 200 highest and lowest genes of every MCPC
   (about 30 minutes, uses the Enrichr web service). `enrichment/filter_significant_genesets.py`
   keeps FDR < 0.001 and writes `results/enrichment/significant_genesets.csv` (Table S2).
4. `interpret_mcpc/` labels each MCPC pole from its significant gene sets with three LLMs
   (Claude Sonnet, Claude Haiku, Codex), using the prompt and parser code of GSAI
   (`gsai_src/`, MIT license, see `gsai_src/PROVENANCE.md`):
   - `python build_gsai_input.py` writes one term list per pole (`gsai_input_terms.csv`).
   - `python build_prompts.py` writes `prompts.json`, the prompts given to all three models.
   - The answers are saved as `claude/responses_sonnet.json` (Sonnet), `claude/responses_haiku.json`
     (Haiku) and `codex/responses_codex.json` (Codex; instructions in
     `codex/CODEX_INSTRUCTIONS.md`). No script here calls an LLM.
   - `python claude/parse_responses.py sonnet`, `python claude/parse_responses.py haiku` and
     `python codex/parse_responses_codex.py` parse the answers into label tables.
   - `python consensus/make_consensus.py` merges the three tables with the consensus label of
     each pole (`consensus/tcga_mcpc32_consensus_labels.csv`, Table S3).

   The input terms, prompts, model answers and label tables are kept in git: the answers
   cannot be regenerated exactly.
5. `survival/survival.py` (run from `tcga.ipynb`) defines the survival cohort (178 PAAD, 506 LUAD, 519 HNSC patients),
   fits cancer-specific PCAs, and runs the univariate Cox models, the cosine comparison and the
   likelihood-ratio tests. `survival/permutation.py` computes the permutation p-values of the
   median-split log-rank test. Both write to `results/survival/`; together they take about a minute.
6. `coarse/coarse.ipynb` pools the 30 cancer types into 10 organ-level groups, fits a rank-10
   decomposition, compares it with the 32 MCPCs (`results/coarse/`) and draws Supplementary
   Figure SI-7B.

## Figures

| Panel | Output (`outputs/`) | Drawn in |
| --- | --- | --- |
| Fig. 3A | schematic | `../cov_cartoon_mockups` |
| Fig. 3B | `fig3B_context_loadings` | `tcga.ipynb` |
| Fig. 3C | `fig3C_MCPC13_violin` | `tcga.ipynb` |
| Fig. 3D | `fig3D_KM_median_split` | `tcga.ipynb` |
| Fig. 3E | `fig3E_cosine` | `tcga.ipynb` |
| Fig. 3F | `fig3F_max_p` | `tcga.ipynb` |
| Fig. 3G | `fig3G_conditional` | `tcga.ipynb` |
| Fig. SI-3 | `figSI3_mcpc_labels` | `tcga.ipynb` |
| Fig. SI-7B | `figSI7B_coarse` | `coarse/coarse.ipynb` |

In the paper, panels 3B, 3D-G and SI-7B are drawn as native PowerPoint shapes from the same
values. The survival statistics quoted in the text (only MCPC13 passes Holm correction across the
32 MCPCs in PAAD; cosine similarities 0.043 and 0.017) are in `results/survival/mcpc_cox_PAAD.csv`
and `cosine_MCPC13_vs_PCs.csv`. The between-type variance shares in Section SI-7.1.2 are in
`results/coarse/mean_spread.csv`.
