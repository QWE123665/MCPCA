#!/bin/bash
#SBATCH -J ortho_ascore_runtime_py
#SBATCH -p shared
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 1-00:00
#SBATCH --array=0-39%4
#SBATCH -o slurm_py_%A_%a.out
#SBATCH -e slurm_py_%A_%a.err

# One array task per trial: draws the trial's tensor, saves it for the
# MATLAB job, and fits the nine Python methods. Jacobi and FFDIAG take
# ~10-25 s per fit, the rest under a few seconds.
# Submit from this folder: cd benchmarks/synthetic_comparison/orthogonal/ascore_runtime

source /n/sw/Miniforge3-25.3.1-0/etc/profile.d/conda.sh
conda activate perturbseq
if [[ "$(which python3)" != *"/envs/perturbseq/"* ]]; then
    echo "FATAL: conda activate perturbseq did not take effect (which python3: $(which python3))" >&2
    exit 1
fi

python3 "$SLURM_SUBMIT_DIR/run_python_methods.py" "$SLURM_ARRAY_TASK_ID"
