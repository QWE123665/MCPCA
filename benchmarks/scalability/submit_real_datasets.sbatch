#!/bin/bash
#SBATCH -J scal_real_datasets
#SBATCH -p sapphire
#SBATCH -c 4
#SBATCH --mem=128G
#SBATCH -t 0-04:00
#SBATCH -o real_datasets_%j.out
#SBATCH -e real_datasets_%j.err

# Times the six real datasets one after another on one node (same core count
# as the synthetic runs). Needs each dataset's files under applications/
# (Perturb-seq's T_base.npy alone is 7.4 GB). Writes
# results/real_dataset_timings.json. Submit from this folder.

CONDA_ENV=perturbseq

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4   # timings use exactly the 4 requested cores
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_cache_${SLURM_JOB_ID}"
python time_real_datasets.py
