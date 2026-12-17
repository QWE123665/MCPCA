#!/bin/bash
#SBATCH -J context_pooling
#SBATCH -p shared
#SBATCH -c 8
#SBATCH --mem=8G
#SBATCH -t 0-06:00
#SBATCH -o context_pooling_%j.out
#SBATCH -e context_pooling_%j.err

# Single job, no array: run_benchmark.py parallelizes internally
# via ProcessPoolExecutor (--workers) and writes one resumable CSV, so a
# re-submission after a timeout/preemption just picks up where it left off
# (already-written trials are skipped). 400 trials of p=100, N=1000,
# r_true=10 decomposed at r_fit in {10,15,20,25} took ~70 min on an 8-core
# laptop; -t 0-06:00 gives ample margin for slower cluster cores.
#
# Submit from this folder (cd benchmarks/context_pooling; sbatch submit.sbatch);
# run_benchmark.py imports mcpca from ../../src.

SCRIPT_DIR="$SLURM_SUBMIT_DIR"
OUT="$SCRIPT_DIR/results/context_pooling_results.csv"

source /n/sw/Miniforge3-25.3.1-0/etc/profile.d/conda.sh
conda activate perturbseq   # reuses the existing env (numpy/scipy already present)

if [[ "$(which python3)" != *"/envs/perturbseq/"* ]]; then
    echo "FATAL: conda activate perturbseq did not take effect (which python3: $(which python3))" >&2
    exit 1
fi

mkdir -p "$SCRIPT_DIR/results"
python3 "$SCRIPT_DIR/run_benchmark.py" --workers 8 --out "$OUT"
