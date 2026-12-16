"""Build the TCGA inputs for tcga.ipynb from the UCSC Xena pan-cancer files.

Raw inputs, from the UCSC Xena TCGA Pan-Cancer Atlas hub, placed (unzipped) in RAW_DIR
(default: data/raw, or the TCGA_RAW_DIR environment variable):

  EB++AdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena   batch-corrected log2(norm count + 1), genes x samples
      https://pancanatlas.xenahubs.net/download/EB++AdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz
  TCGA_phenotype_denseDataOnlyDownload.tsv               sample annotations (_primary_disease, sample_type)
      https://pancanatlas.xenahubs.net/download/TCGA_phenotype_denseDataOnlyDownload.tsv.gz
  Survival_SupplementalTable_S1_20171025_xena_sp         TCGA-CDR survival table (used by survival/)
      https://pancanatlas.xenahubs.net/download/Survival_SupplementalTable_S1_20171025_xena_sp

Selection: primary tumors of cancer types with more than 50 samples in the phenotype table
(30 types, 10,509 tumors). Selected samples that are absent from the expression file
enter as all-zero profiles.

Outputs in data/:
  T.npy                  (1000, 1000, 30) PC-by-PC covariance per cancer type
  context_labels.npy     (30,) cancer types, in the order of the third axis of T
  X_pc.npy               (10509, 1000) PCA scores
  X_pc_groups.npy        (10509,) cancer type of each sample
  sample_ids.npy         (10509,) TCGA sample barcodes, row order of X_pc
  has_expression.npy     (10509,) False for the samples entered as all-zero profiles
  pca_components.npy     (1000, 20531) PCA loadings, rows orthonormal
  genes.npy              (20531,) gene symbols, column order of pca_components
  survival_expression.npz  expression of the measured PAAD, LUAD and HNSC primary tumors (for survival/)

The full PCA needs about 16 GB of memory; run it on the cluster (make_data.sbatch).
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

HERE = Path(__file__).resolve().parent
RAW = Path(os.environ.get('TCGA_RAW_DIR', HERE / 'data' / 'raw'))
OUT = HERE / 'data'
N_PC = 1000
MIN_SAMPLES = 50
SURVIVAL_CANCERS = ['pancreatic adenocarcinoma', 'lung adenocarcinoma', 'head & neck squamous cell carcinoma']

OUT.mkdir(exist_ok=True)
expr = pd.read_csv(RAW / 'EB++AdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena', sep='\t')
info = pd.read_csv(RAW / 'TCGA_phenotype_denseDataOnlyDownload.tsv', sep='\t', index_col=0)

counts = info['_primary_disease'].value_counts()
keep = info['_primary_disease'].isin(counts[counts > MIN_SAMPLES].index) & (info['sample_type'] == 'Primary Tumor')
samples = info.index[keep].values
x = expr.reindex(samples, axis=1).T.fillna(0)
label = info['_primary_disease'].loc[x.index]
genes = expr['sample'].astype(str).values
missing = ~x.index.isin(expr.columns)
print(f'{x.shape[0]} primary tumors, {label.nunique()} cancer types; '
      f'{missing.sum()} have no expression profile and are all-zero')

pca = PCA(n_components=N_PC, random_state=418)
X_pc = pd.DataFrame(pca.fit_transform(x), index=x.index)
print('explained variance of', N_PC, 'PCs:', pca.explained_variance_ratio_.sum())

covs = X_pc.groupby(label).apply(lambda w: np.cov(w.T))
T = np.stack(covs, axis=2)

np.save(OUT / 'T.npy', T)
np.save(OUT / 'context_labels.npy', np.array(covs.index))
np.save(OUT / 'X_pc.npy', X_pc.values)
np.save(OUT / 'X_pc_groups.npy', label.values)
np.save(OUT / 'sample_ids.npy', x.index.values.astype(str))
np.save(OUT / 'has_expression.npy', ~missing)
np.save(OUT / 'pca_components.npy', pca.components_)
np.save(OUT / 'genes.npy', genes)

# Measured primary tumors of the three survival cancers, for the cancer-specific PCAs in survival/.
measured = keep & info.index.isin(expr.columns) & info['_primary_disease'].isin(SURVIVAL_CANCERS)
ids = info.index[measured]
np.savez_compressed(OUT / 'survival_expression.npz', X=expr.loc[:, ids].fillna(0).to_numpy(float).T,
                    patients=ids.to_numpy(dtype=str), genes=genes)
print('saved', T.shape, X_pc.shape, 'survival expression', len(ids))
