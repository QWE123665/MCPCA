#!/bin/bash
#SBATCH -J pkr_matlab
#SBATCH -p shared
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 2-00:00
#SBATCH --array=0-32%4
#SBATCH -o logs/matlab_%A_%a.out
#SBATCH -e logs/matlab_%A_%a.err
# One task per (sweep, value) point; at most 4 MATLAB tasks at once. Each task
# needs that point's tensors from submit_python.sbatch, so submit after it:
#   mkdir -p logs && sbatch --dependency=afterok:<python_jobid> submit_matlab.sbatch
# MINF dominates the runtime. Set TENSORLAB_PATH below to your Tensorlab 2016-03-28 copy.

OUT_DIR=${OUT_DIR:-/n/netscratch/aseigal_lab/Everyone/$USER/pkr_sweep}   # same as submit_python.sbatch

export TENSORLAB_PATH=$HOME/MATLAB/tensorlab_2016-03-28
module load matlab/R2024b-fasrc01
cd "$SLURM_SUBMIT_DIR"
matlab -nodisplay -nosplash -batch "run_matlab_methods($SLURM_ARRAY_TASK_ID, '$OUT_DIR')"
