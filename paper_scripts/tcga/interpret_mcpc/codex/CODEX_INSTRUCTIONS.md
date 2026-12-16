# Instructions for the Codex (GPT) interpretation run

Paste the block below into Codex, started in `paper_scripts/tcga/interpret_mcpc/`, after
`claude/prompts.json` has been built. Use a fresh session with no earlier MCPC context.

---

You are one of three independent annotators for gene-set enrichment results. Work blind.

Rules:
1. Read ONLY `claude/prompts.json`. Do not open any other file under `interpret_mcpc/`, or any `responses*`, `*labels*`, `consensus*` file. Do not look at other models' answers.
2. The file is a JSON object `{id: prompt_text}`. Each id is `<MCPC>_<pole>` with MCPC in 1-32 and pole `top` or `bottom`. Each prompt is a complete instruction ending in a list of enriched terms (CellMarker, GO Biological Process, MSigDB Hallmark; each with its FDR).
3. Read every prompt in full and answer each one exactly as its own instructions say, from your training knowledge, using all supplied terms. Do not summarize, sample or truncate the term lists before interpreting. Do not infer anything about which cancer a factor belongs to.
4. Each answer must begin with `Process: <name> (<score>)` where `<score>` is a two-decimal number from 0.00 to 1.00, followed by a concise factual analysis, exactly the format the prompt requests. Use a low score when the terms are few, weak or incoherent, and say so; use "Process: System of unrelated enriched terms (0.00)" when there is no coherent signal.
5. Write one JSON file, `codex/responses_codex.json`, mapping every id in `claude/prompts.json` to its answer text. It must contain exactly the same set of ids as the prompt file, with no extras and no missing ids.
6. When finished, write `codex/run_metadata.json` with: `configured_model`, `independent_blinding` (true/false), `input_sha256` (sha256 of `claude/prompts.json`), `row_count`, and one sentence on how you handled very short term lists.
7. Do not modify any other file. Do not run any parser.

---

Then run `python finalize_results_codex.py`, which parses the answers with the vendored GSAI `process_analysis` parser.
