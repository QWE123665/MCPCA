# Provenance

Vendored unmodified (except as noted) from:
https://github.com/idekerlab/llm_evaluation_for_gene_set_interpretation
(the code behind https://idekerlab.ucsd.edu/gsai/, Hu et al. 2024 -- "GSAI").
Cloned 2026-11-13. MIT License, copyright UC San Diego Trey Ideker Lab -- see
LICENSE in this folder.

Files kept:
- `constant.py` -- shared constants (SEED=42, QUERY_CONTEXT, TEMP=0.0, etc.)
- `query_llm_for_analysis.py` -- their actual batch-run driver (dispatches on
  model name: gpt-* -> OpenAI, gemini-* -> Google, else -> a local/server model)
- `utils/prompt_factory.py` -- their actual prompt-construction functions,
  in particular `make_user_prompt_with_score`, the one their own
  `query_llm_for_analysis.py` calls
- `utils/llm_analysis_utils.py` -- `process_analysis` (parses the model's
  `Process: <name> (<score>)` response into name/score/analysis) and
  `save_progress`
- `utils/openai_query.py`, `utils/genai_query.py`, `utils/server_model_query.py`
  -- their model-backend callers, unmodified, kept for when a real API key is
  available

Not modified in any of the above files.

## What's different about our use of this code

GSAI's own methodology takes a **list of genes** per row and asks the LLM to
name the biological process they share (`make_user_prompt_with_score` builds
a "Here are the interacting proteins: Proteins: <g1>, <g2>, ..." prompt).

We are instead feeding it a **list of already-enriched Enrichr terms** per
(MCPC, direction) -- see `../build_gsai_input.py` / `../gsai_input_terms.csv`
-- because our input is the output of our own GSEA step
(`../../mcpc_rank32_significant_genesets.csv`, FDR<0.001), not a raw gene
list. `make_user_prompt_with_score(genes, ...)` is agnostic to what strings
are in the `genes` list -- it just joins them with ", " -- so we call it
completely unmodified, passing our term strings in place of gene symbols.
The "Proteins:" wording in their template is therefore literally describing
enriched term names, not gene symbols, in our runs; everything else about
the prompt (instructions, scoring rubric, one-shot example, output format)
is exactly theirs.

`../claude/run_with_claude.py` calls `make_user_prompt_with_score` and
`process_analysis` directly from this vendored code (no reimplementation),
and substitutes a real Claude API/model call for the one step this
environment can't make for free: the actual LLM query.
