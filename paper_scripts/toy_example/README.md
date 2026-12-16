# Toy example (Figure 1)

Three synthetic 2-D contexts sharing two non-orthogonal MCPC directions.

| File | Produces |
|---|---|
| `three_context_figure1.ipynb` | Fig. 1 top and bottom panels, and the SI tensor-decomposition schematic |
| `three_context_gaussian_panelB.py` | Fig. 1 panel B, with Gaussian-sampled contexts |

Figures are written to `outputs/` (git-ignored), which is created on first run. Everything is seeded, so rerunning reproduces the figures exactly.

```bash
jupyter nbconvert --to notebook --execute three_context_figure1.ipynb --output /tmp/toy_run.ipynb
python three_context_gaussian_panelB.py
```
