#!/bin/bash
#SBATCH -J perturbseq_decompose
#SBATCH -p shared
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 0-04:00
#SBATCH --array=0-9
#SBATCH -o decompose_%A_%a.out
#SBATCH -e decompose_%A_%a.err

# One array task per rank (5, 10, ..., 50). Needs data/ from make_data.sbatch.
# Submit from this folder: sbatch decompose.sbatch

CONDA_ENV=perturbseq    # environment with mcpca installed (pip install -e <repo root>)

RANKS=(5 10 15 20 25 30 35 40 45 50)

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
python decompose.py --rank "${RANKS[$SLURM_ARRAY_TASK_ID]}"
