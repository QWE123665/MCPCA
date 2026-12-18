#!/bin/bash
#SBATCH -J recon_nls
#SBATCH -p shared
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 0-06:00
#SBATCH --array=0-17%4
#SBATCH -o logs/matlab_%A_%a.out
#SBATCH -e logs/matlab_%A_%a.err
# One task per sample size (N_idx 0-17); at most 4 MATLAB tasks at once.
# Submit from this folder after ../generate_trials.py has written ../data/trials/:
#   mkdir -p logs && sbatch submit_matlab.sbatch
# Set TENSORLAB_PATH below to your Tensorlab 2016-03-28 copy.

export TENSORLAB_PATH=$HOME/MATLAB/tensorlab_2016-03-28
module load matlab/R2024b-fasrc01
cd "$SLURM_SUBMIT_DIR"
matlab -nodisplay -nosplash -batch "run_matlab_fits($SLURM_ARRAY_TASK_ID)"
