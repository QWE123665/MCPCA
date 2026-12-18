#!/bin/bash
#SBATCH -J scal_matched_noise
#SBATCH -p sapphire
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 0-08:00
#SBATCH --array=0-4
#SBATCH -o matched_noise_%A_%a.out
#SBATCH -e matched_noise_%A_%a.err

# One array task per matched-noise family except perturbseq
# (submit_matched_noise_perturbseq.sbatch). Each task writes its own
# results/matched_noise/<family>.csv. Submit from this folder.

CONDA_ENV=perturbseq    # environment with numpy, scipy, numba, pandas
FAMILIES=(mnist hm tcga luca bert)

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4   # timings use exactly the 4 requested cores
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_cache_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
python run_matched_noise.py --families "${FAMILIES[$SLURM_ARRAY_TASK_ID]}"
