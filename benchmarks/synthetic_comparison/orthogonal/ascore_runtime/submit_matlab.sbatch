#!/bin/bash
#SBATCH -J ortho_ascore_runtime_mat
#SBATCH -p shared
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 1-00:00
#SBATCH --array=0-39%4
#SBATCH -o slurm_mat_%A_%a.out
#SBATCH -e slurm_mat_%A_%a.err

# One array task per trial: the five Tensorlab methods on the tensor that
# the matching submit_python.sbatch task saved, so submit after it:
#   sbatch --dependency=afterok:<python_jobid> submit_matlab.sbatch
# Submit from this folder: cd benchmarks/synthetic_comparison/orthogonal/ascore_runtime

export TENSORLAB_PATH=${TENSORLAB_PATH:-$HOME/MATLAB/tensorlab_2016-03-28}
module load matlab/R2024b-fasrc01
cd "$SLURM_SUBMIT_DIR"
matlab -nodisplay -nosplash -batch "run_matlab_methods($SLURM_ARRAY_TASK_ID)"
