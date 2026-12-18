#!/bin/bash
#SBATCH -J rank_selection_mnist
#SBATCH -p shared
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 0-12:00
#SBATCH -o rank_selection_%j.out
#SBATCH -e rank_selection_%j.err

# Submit from this folder: sbatch rank_selection.sbatch
# CONDA_ENV: an environment with numpy and scipy.
CONDA_ENV=${CONDA_ENV:-mcpca}

set -euo pipefail
source /n/sw/Miniforge3-25.3.1-0/etc/profile.d/conda.sh
conda activate "$CONDA_ENV"
python rank_selection.py --cache-dir cache
