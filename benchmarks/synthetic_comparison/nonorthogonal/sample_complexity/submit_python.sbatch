#!/bin/bash
#SBATCH -J samplecomplex_python
#SBATCH -p shared
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 0-12:00
#SBATCH --array=0-17
#SBATCH -o logs/python_%A_%a.out
#SBATCH -e logs/python_%A_%a.err
# One task per sample size (N_idx 0-17). Submit from this folder after
# ../generate_trials.py has written ../data/trials/:
#   mkdir -p logs && sbatch submit_python.sbatch
# FFDIAG and QRJ1D dominate (~30-50 s per call on the cluster); a task takes ~30 min.
# Edit the conda environment below; it needs numpy, scipy, scikit-learn, tensorly, numba.

source /n/sw/Miniforge3-25.3.1-0/etc/profile.d/conda.sh
conda activate perturbseq
export MPLBACKEND=Agg
cd "$SLURM_SUBMIT_DIR"
python run_python_methods.py "$SLURM_ARRAY_TASK_ID"
