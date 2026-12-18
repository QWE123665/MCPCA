#!/bin/bash
#SBATCH -J ortho_sample_complexity_py
#SBATCH -p shared
#SBATCH -c 2
#SBATCH --mem=32G
#SBATCH -t 1-00:00
#SBATCH --array=0-17%4
#SBATCH -o slurm_py_%A_%a.out
#SBATCH -e slurm_py_%A_%a.err

# One array task per sample size (N_idx 0-17): the nine Python methods,
# 20 repeats each, on data/trials/trial_N<idx>.mat (run generate_trials.py
# first). Jacobi and FFDIAG take ~10-25 s per fit, the rest a few seconds.
# Submit from this folder: cd benchmarks/synthetic_comparison/orthogonal/sample_complexity

source /n/sw/Miniforge3-25.3.1-0/etc/profile.d/conda.sh
conda activate perturbseq
if [[ "$(which python3)" != *"/envs/perturbseq/"* ]]; then
    echo "FATAL: conda activate perturbseq did not take effect (which python3: $(which python3))" >&2
    exit 1
fi

python3 "$SLURM_SUBMIT_DIR/run_python_methods.py" "$SLURM_ARRAY_TASK_ID"
