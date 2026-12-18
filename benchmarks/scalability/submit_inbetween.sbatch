#!/bin/bash
#SBATCH -J scal_inbetween
#SBATCH -p sapphire
#SBATCH -c 4
#SBATCH --mem=250G
#SBATCH -t 0-06:00
#SBATCH --array=0-19
#SBATCH -o inbetween_%A_%a.out
#SBATCH -e inbetween_%A_%a.err

# One array task per bin of the in-between grid (run_inbetween.py splits the
# 90 points into 20 bins of similar estimated runtime). The largest point,
# p=2500 k=800, needs ~80 GB for the tensor and its noise. Each task writes
# its own results/inbetween/task<i>.csv. Submit from this folder.

CONDA_ENV=perturbseq

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4   # timings use exactly the 4 requested cores
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_cache_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
python run_inbetween.py --task-id "$SLURM_ARRAY_TASK_ID" --n-tasks 20
