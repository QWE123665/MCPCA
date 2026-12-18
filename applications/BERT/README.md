# BERT embeddings of “human”: MCPCA analysis

MCPCA (rank 10, seed 18) of BERT embeddings of the word “human” in Project Gutenberg
sentences. Two forms (Fiction, Science/Philosophy) × six 20-year periods (1800–1920)
give 12 contexts. A book belongs to the period `(start, start+20]`.
Factors studied: **MCPC4** and **MCPC8** (sorted indices).

## Contents

| Path | What it is |
|---|---|
| `bert.ipynb` | The analysis: covariance tensor → MCPCA fit → Figure 5 panels C–I → Tables S6–S7. Run top to bottom from this folder. |
| `data_generation/` | Scripts and data that build the sentence/embedding files the notebook reads. |
| `outputs/` | Figure 5 panels (`fig5C`–`fig5I`, PNG and PDF) and `BERT_supplement_tables.xlsx` (Tables S6–S7 and their details). |
| `results/` | The fitted `A`/`B`, the factor mapping and CSV tables. |
| `rank_selection/` | Robustness-based choice of rank 10 (SI rank-selection figure, panel c); see its README. |

## Data

The processed data used in the paper is in [`BERT.zip`](https://drive.google.com/file/d/15fCiRE7pdbsnjOrKRIw5HZrQHqje4nUF/view?usp=drive_link) (in the [MCPCA_data Google Drive folder](https://drive.google.com/drive/folders/1aDvzXkTN8XeibHVKSMj-bgmHThXzBGho)):

| File | Content |
|---|---|
| `data_generation/human_sentences_final.parquet` | 135,219 sentences with book title, author, year, form, period and context |
| `data_generation/human_embeddings_final.npy` | 135,219 × 768 BERT embeddings of “human”, row-aligned with the parquet |
| `data_generation/ds_metadata.pkl` | per-book Project Gutenberg subjects and form labels |
| `data_generation/metadata.csv` | PG-19 book list (id, title, year, URL), the input of step 2 below |

Unzip it here to run the notebook directly.

## Data pipeline (`data_generation/`, run from that folder, in order)

1. `extract_human_hf_dataset.py`: sentences containing “human” → `human_sentences.csv`
2. `01_join_metadata.py`: book metadata and form labels → `ds_metadata.pkl` (needs `metadata.csv`)
3. `02_compute_human_embeddings_mps.py`: BERT embeddings → `human_embeddings.npy`, `human_sentences_with_embeddings.parquet`
4. `03_build_final_dataset.py`: periods and contexts → `human_sentences_final.parquet`, `human_embeddings_final.npy`

The notebook reads only the two `*_final` files and `ds_metadata.pkl`.

## Requirements

The `mcpca` package from this repository (`../../src`), plus numpy, pandas, scipy,
scikit-learn, matplotlib, seaborn and openpyxl. Steps 1–3 also need `datasets`, `nltk`,
`torch` and `transformers`.
