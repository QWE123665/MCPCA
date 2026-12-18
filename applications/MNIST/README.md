# MNIST digit-blend experiment

Semi-synthetic contexts: grass/cloud texture patches, with blended MNIST digits in two of the three contexts. MCPCA at rank 18 recovers the background and the digit 0, 1, 2 components, and is compared with other tensor and joint-diagonalization methods.

| File | Role |
|---|---|
| `make_data.py` | Builds `data/background.npy`, `data/foreground_0_2.npy`, `data/foreground_1_2.npy` |
| `mnist_mcpca_rank18.ipynb` | Covariance tensor, MCPCA decomposition, PCA-SVD and PCA-C baselines |
| `comparison_methods/run_comparison_methods.m` | MATLAB comparison methods (HOGSVD, Jennrich, SVD, PCA-STACK, FFDIAG, QRJ1D, Tensorlab ALS/NLS/MINF) |
| `make_figures.py` | Main-figure panels E, F, G and supplementary figure S2 panels D, E |
| `rank_selection/` | Robustness-based choice of rank 18 (SI rank-selection figure, panel a); see its README |

## Data

The exact data used in the paper is in `MNIST.zip` (`data/*.npy`) in the [MCPCA_data Google Drive folder](https://drive.google.com/drive/folders/1aDvzXkTN8XeibHVKSMj-bgmHThXzBGho). Unzip it here. Alternatively, `make_data.py` rebuilds the data from MNIST and ImageNet grass/cloud images; see its docstring.

## Run

```bash
jupyter nbconvert --to notebook --execute --inplace mnist_mcpca_rank18.ipynb
cd comparison_methods && matlab -batch run_comparison_methods && cd ..
python make_figures.py
```

Generated files (`data/`, `results/`, `outputs/`, `comparison_methods/*.mat`) are not tracked by git.
