#!/bin/bash
#SBATCH -J tcga_make_data
#SBATCH -p sapphire
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-04:00
#SBATCH -o make_data_%j.out
#SBATCH -e make_data_%j.err

# Downloads the three UCSC Xena files (if not already there) and runs make_data.py.
# Submit from this folder: sbatch make_data.sbatch

RAW_DIR=data/raw          # where the unzipped Xena files are kept
CONDA_ENV=mcpca           # environment with scikit-learn, pandas, numpy

HUB=https://pancanatlas.xenahubs.net/download

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p "$RAW_DIR"
for f in EB++AdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena TCGA_phenotype_denseDataOnlyDownload.tsv; do
    if [ ! -s "$RAW_DIR/$f" ]; then
        wget -O "$RAW_DIR/$f.gz" "$HUB/$f.gz"
        gunzip -f "$RAW_DIR/$f.gz"
    fi
done
f=Survival_SupplementalTable_S1_20171025_xena_sp
[ -s "$RAW_DIR/$f" ] || wget -O "$RAW_DIR/$f" "$HUB/$f"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
TCGA_RAW_DIR="$RAW_DIR" python make_data.py
