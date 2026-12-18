#!/bin/bash
#SBATCH -J recon_mcpca
#SBATCH -p shared
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 0-02:00
#SBATCH --array=0-17
#SBATCH -o logs/python_%A_%a.out
#SBATCH -e logs/python_%A_%a.err
# One task per sample size (N_idx 0-17). Submit from this folder after
# ../generate_trials.py has written ../data/trials/:
#   mkdir -p logs && sbatch submit_python.sbatch
# Edit the conda environment below.

source /n/sw/Miniforge3-25.3.1-0/etc/profile.d/conda.sh
conda activate perturbseq
cd "$SLURM_SUBMIT_DIR"
python run_python_fits.py "$SLURM_ARRAY_TASK_ID"
