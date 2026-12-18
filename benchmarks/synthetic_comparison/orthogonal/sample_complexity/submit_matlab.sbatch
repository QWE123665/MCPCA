#!/bin/bash
#SBATCH -J ortho_sample_complexity_mat
#SBATCH -p shared
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 1-00:00
#SBATCH --array=0-17%4
#SBATCH -o slurm_mat_%A_%a.out
#SBATCH -e slurm_mat_%A_%a.err

# One array task per sample size (N_idx 0-17): the five Tensorlab methods,
# 20 repeats each, on data/trials/trial_N<idx>.mat (run generate_trials.py
# first). Independent of submit_python.sbatch; both can run at once.
# Submit from this folder: cd benchmarks/synthetic_comparison/orthogonal/sample_complexity

export TENSORLAB_PATH=${TENSORLAB_PATH:-$HOME/MATLAB/tensorlab_2016-03-28}
module load matlab/R2024b-fasrc01
cd "$SLURM_SUBMIT_DIR"
matlab -nodisplay -nosplash -batch "run_matlab_methods($SLURM_ARRAY_TASK_ID)"
