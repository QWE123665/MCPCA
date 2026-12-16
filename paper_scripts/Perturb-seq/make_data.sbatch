#!/bin/bash
#SBATCH -J perturbseq_make_data
#SBATCH -p sapphire
#SBATCH -c 8
#SBATCH --mem=200G
#SBATCH -t 0-03:00
#SBATCH -o make_data_%j.out
#SBATCH -e make_data_%j.err

# Downloads the Replogle et al. 2022 K562 single-cell file (if not already there) and runs make_data.py.
# Submit from this folder: sbatch make_data.sbatch
# data/ (about 10 GB) can be a symlink to scratch storage.

RAW_DIR=/path/to/scratch/perturbseq_raw     # where the 65.8 GB .h5ad is kept
CONDA_ENV=perturbseq                        # environment with anndata, scikit-learn, pandas, numpy

H5AD="$RAW_DIR/K562_gwps_raw_singlecell_01.h5ad"
URL=https://ndownloader.figshare.com/files/35775507
EXPECTED_BYTES=65830941948

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p "$RAW_DIR"

if [ "$(stat -c%s "$H5AD" 2>/dev/null || echo 0)" -ne "$EXPECTED_BYTES" ]; then
    wget -c -O "$H5AD" "$URL"     # -c resumes a partial download
fi
actual=$(stat -c%s "$H5AD")
if [ "$actual" -ne "$EXPECTED_BYTES" ]; then
    echo "size mismatch: $actual bytes, expected $EXPECTED_BYTES; resubmit to resume the download" >&2
    exit 1
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
python make_data.py --h5ad "$H5AD"
