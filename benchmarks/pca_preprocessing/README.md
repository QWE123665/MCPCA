# PCA preprocessing before decomposing

For large p, should MCPCA decompose the data directly, or PCA-reduce the
**data** to `p_reduced < p` dimensions first and lift the result back? The
experiment starts from raw Gaussian samples, as in a real MCPCA analysis.

## Setup
- p = 1000 features, k = 50 contexts, r = 20 components.
- `A*`: 1000x20, N(0,1) entries, unit-norm columns. Each context has its own
  sparse non-negative loading `B_i` (each entry active with probability 0.5,
  value `|N(0,1)|`; redrawn until every component is active in some context)
  and component scales `lam_j = exp(2u_j - 1)`, `u_j ~ U(0,1)`; `w_i = lam * B_i`.
- Data: `N = 5000` samples per context, `x = A (sqrt(w_i) * g)` with
  `g ~ N(0, I_r)`, i.e. `x ~ N(0, A diag(w_i) A^T)`. Every sample lies in the
  r-dimensional span of `A*`. `S_i` = the context's sample covariance (centered
  on its own mean).
- **Direct:** decompose `{S_i}` at rank r -> `A_full`.
- **PCA preprocessing:** `V` = top-`p_reduced` eigenvectors of the sample
  covariance of all `k*N` samples pooled and centered on the global mean
  (standard PCA of the full data). Projecting the data onto `V` and taking
  per-context covariances equals `V^T S_i V`. Decompose that and lift back,
  `A_lifted = V A_red`.
  - `p_reduced >= r`: rank r, one-to-one greedy matching.
  - `p_reduced < r`: rank `p_reduced`, each true component scored by its best
    |cosine| among the fitted columns (no exclusive assignment).
- `p_reduced` in {5, 8, 10, 12, 15, 18, 20, 21, 25, 30, 40, 50, 65, 80, 100,
  130, 160, 200}. 40 trials, each seeded by its index.
- Figure: y = 1 - Ascore (Ascore = `A_lifted` vs `A*`), log scale; point =
  1 - mean Ascore over trials, error bars = interquartile range; dashed line =
  direct decomposition vs the truth; dotted line = `p_reduced = r`.

## Files
| File | |
|---|---|
| `run_benchmark.py` | Runs the experiment -> `results/pca_preprocessing_results.csv` (720 rows; resumable, one trial written at a time). |
| `make_figures.py` | Figure -> `figures/pca_preprocessing.{png,pdf}`. |

`results/` and `figures/` are git-ignored; regenerate them with

```
python run_benchmark.py --trials 40 --workers 4   # ~15 min (~80 s per trial per worker); ~2 GB per worker
python make_figures.py
```
