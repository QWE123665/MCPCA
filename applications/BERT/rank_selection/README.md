# BERT rank selection (SI figure "Robustness-based rank selection", panel c)

Chooses the BERT rank (10) by robustness. For each candidate rank r = 2..20,
`mcpca.run_rank_selection` compares, by Ascore (mean |cosine| of greedily matched columns of A):

- decompositions from 10 random initializations (all 45 pairs);
- 10 bootstrap decompositions with the decomposition of the original tensor (seed 18); the bootstrap uses
  whole books resampled with replacement, keeping each book's sentences in their contexts;
- rank-r with rank-(r+5) decompositions from the same seed.

`mcpca.robustness_scores` turns these into S(r; τ) = min over criteria of mean [min(Ascore/τ, 1)]³;
the figure uses τ = 0.85.

| File | What it does |
|---|---|
| `rank_selection.py` | Builds the tensor and 10 bootstrap tensors, runs the sweep, writes `results/rank_selection.json` and the interactive page `results/rank_selection.html` (opened in a browser when run on a desktop) |
| `rank_selection.sbatch` | Runs `rank_selection.py` as a SLURM job (it takes hours) |
| `make_figure.py` | Draws `outputs/rank_selection.png` and `.pdf` |

Input: ../data_generation/human_sentences_final.parquet and human_embeddings_final.npy.

```
sbatch rank_selection.sbatch            # CONDA_ENV: an environment with numpy, scipy, pandas and pyarrow
python make_figure.py
```
