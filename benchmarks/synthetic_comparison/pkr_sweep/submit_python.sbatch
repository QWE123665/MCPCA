#!/bin/bash
#SBATCH -J pkr_python
#SBATCH -p shared
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 2-00:00
#SBATCH --array=0-32
#SBATCH -o logs/python_%A_%a.out
#SBATCH -e logs/python_%A_%a.err
# One task per (sweep, value) point (0-9 p, 10-20 k, 21-32 r), 40 trials each.
# Submit from this folder:
#   mkdir -p logs && sbatch submit_python.sbatch
# OUT_DIR holds the per-point CSVs and the tensors for submit_matlab.sbatch
# (tens of GB in total), so point it at scratch space.
# QRJ1D dominates (~5 s per call at p=100, growing ~p^2); the p=400 point takes
# about an hour. Resubmit a timed-out index alone with --array=<index>.
# Edit the conda environment below; it needs numpy, scipy, scikit-learn, tensorly, numba.

OUT_DIR=${OUT_DIR:-/n/netscratch/aseigal_lab/Everyone/$USER/pkr_sweep}

source /n/sw/Miniforge3-25.3.1-0/etc/profile.d/conda.sh
conda activate perturbseq
export MPLBACKEND=Agg
cd "$SLURM_SUBMIT_DIR"
python run_python_methods.py "$SLURM_ARRAY_TASK_ID" "$OUT_DIR"
