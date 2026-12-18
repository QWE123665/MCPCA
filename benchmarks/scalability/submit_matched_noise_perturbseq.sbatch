#!/bin/bash
#SBATCH -J scal_matched_noise_perturbseq
#SBATCH -p sapphire
#SBATCH -c 4
#SBATCH --mem=300G
#SBATCH -t 0-08:00
#SBATCH -o matched_noise_perturbseq_%j.out
#SBATCH -e matched_noise_perturbseq_%j.err

# The perturbseq matched-noise family (k=1364): at p=2500 the tensor and its
# noise array take ~136 GB together. Writes results/matched_noise/perturbseq.csv.
# Submit from this folder.

CONDA_ENV=perturbseq

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4   # timings use exactly the 4 requested cores
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_cache_${SLURM_JOB_ID}"
python run_matched_noise.py --families perturbseq
