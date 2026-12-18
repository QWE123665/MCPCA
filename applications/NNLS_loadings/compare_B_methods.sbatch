#!/bin/bash
#SBATCH -J NNLS_loadings
#SBATCH -p shared
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 0-01:00
#SBATCH -o compare_B_methods_%j.out
#SBATCH -e compare_B_methods_%j.err

# Perturb-seq MSPM row: decomposes the 7.4 GB tensor again (rank 15, seed 0). Reads
# ../Perturb-seq/data/T_base.npy and ../Perturb-seq/results/A_r15.npy; writes only results/ and outputs/ here.
# Submit from this folder: sbatch compare_B_methods.sbatch
# CONDA_ENV: an environment with numpy, scipy, pandas and matplotlib (imported by mcpca).
CONDA_ENV=${CONDA_ENV:-mcpca}

set -euo pipefail
source /n/sw/Miniforge3-25.3.1-0/etc/profile.d/conda.sh
conda activate "$CONDA_ENV"
python compare_B_methods.py perturbseq --rerun-saved
