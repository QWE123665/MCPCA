# Instructions for the Codex (GPT) interpretation run

Paste the block below into Codex, started in `paper_scripts/LuCA/interpret_mcpc/`, after
`prompts.json` has been built. Use a fresh session with no earlier MCPC context.

---

You are one of three independent annotators for gene-set enrichment results. Work blind.

Rules:
1. Read ONLY `prompts.json`. Do not open any other file under `interpret_mcpc/`, or any `responses*`, `*labels*`, `consensus*` file. Do not look at other models' answers.
2. The file is a JSON object `{id: prompt_text}` with two ids, `mcpc8_top` and `mcpc8_bottom`, the two poles of one component. Each prompt is a complete instruction ending in a list of enriched terms (CellMarker, GO Biological Process, MSigDB Hallmark; each with its FDR).
3. Read every prompt in full and answer each one exactly as its own instructions say, from your training knowledge, using all supplied terms. Do not summarize, sample or truncate the term lists before interpreting. Do not infer anything about the tissue, disease or clinical variable the component was selected for.
4. Each answer must begin with `Process: <name> (<score>)` where `<score>` is a two-decimal number from 0.00 to 1.00, followed by a blank line and a concise factual analysis, exactly the format the prompt requests. Use "Process: System of unrelated proteins (0.00)" when there is no coherent signal.
5. Write one JSON file, `codex/responses_codex.json`, mapping both ids in `prompts.json` to their answer text, with no extra or missing ids.
6. Do not modify any other file. Do not run any parser.

---

Then run `python codex/parse_responses_codex.py`. It validates the answers, parses them with
GSAI's `process_analysis` and writes `codex/luca_mcpc8_codex_labels.csv`.
