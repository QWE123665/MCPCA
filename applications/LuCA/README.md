# LuCA lung adenocarcinoma (Figure 4, Tables S4 and S5)

MCPCA of lung adenocarcinoma cancer cells from the LuCA extended atlas: 25,316 cells from 39
donors, 17,764 genes reduced to 1000 PCs, with one covariance matrix of the PC scores per donor.
A rank sweep (2–20) with a Benjamini-Hochberg-corrected test against cancer stage selects MCPC8
of the rank-12 decomposition.

## Data

Download the LuCA **extended** atlas as an `.h5ad` from CELLxGENE (dataset version
`5b319723-5f04-40b9-b044-1683e8a913e5`, 1,283,972 cells, about 18 GB) and save it as
`data/luca.h5ad`:

```bash
curl -L -o data/luca.h5ad https://datasets.cellxgene.cziscience.com/5b319723-5f04-40b9-b044-1683e8a913e5.h5ad
```

## Steps

1. `python make_data.py` selects the cells and genes, fits the 1000-component PCA and builds
   the 39-donor covariance tensor. Output goes to `data/`. It needs about 6 GB of RAM.
2. `luca.ipynb` runs the rank sweep, the analysis of the chosen component (Figure 4 panels) and
   the Enrichr gene-set enrichment. It writes these tables to `results/`:
   - `rank_sweep_fdr_results.csv`
   - `luca_enrichment_full.csv`
   - `luca_significant_genesets.csv` (Table S4)

   The sweep and the enrichment are cached in `results/`; delete those files to recompute
   them. Recomputing the enrichment queries the Enrichr web service.
3. `interpret_mcpc/` labels the two poles of MCPC8 from their significant gene sets with three
   LLMs (Claude Sonnet, Claude Haiku, Codex), using the prompt and parser code of GSAI
   (`../TCGA/interpret_mcpc/gsai_src/`, MIT license, see its `PROVENANCE.md`):
   - `python build_gsai_input.py` reads Table S4 and writes one term list per pole
     (`gsai_input_terms.csv`).
   - `python build_prompts.py` writes `prompts.json`, the prompts given to all three models.
   - The answers are saved as `claude/responses_sonnet.json` (Sonnet), `claude/responses_haiku.json`
     (Haiku) and `codex/responses_codex.json` (Codex; instructions in
     `codex/CODEX_INSTRUCTIONS.md`). No script here calls an LLM.
   - `python claude/parse_responses.py sonnet`, `python claude/parse_responses.py haiku` and
     `python codex/parse_responses_codex.py` parse the answers into label tables.
   - `python consensus/make_consensus.py` merges the three tables with the consensus label of
     each pole, written by hand in that script. These are the pole interpretations of MCPC8
     used in the paper (`consensus/luca_mcpc8_consensus_labels.csv`).

   The input terms, prompts, model answers and label tables are kept in git: the answers
   cannot be regenerated exactly.
