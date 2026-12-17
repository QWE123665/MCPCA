"""Keep the gene sets with FDR < 0.001 for each MCPC pole (Supplementary Table S2).

Input : ../results/enrichment/enrichr_results.pkl (from run_gsea.py).
Output: ../results/enrichment/significant_genesets.csv, sorted by MCPC then adjusted p-value.
"""
from pathlib import Path

import pandas as pd

FDR_THRESHOLD = 0.001
DIR = Path(__file__).resolve().parent.parent / 'results' / 'enrichment'

res = pd.read_pickle(DIR / 'enrichr_results.pkl').reset_index().rename(columns={
    'level_0': 'Gene Set Collection', 'level_1': 'MCPC', 'level_2': 'Top or Bottom'})
sig = res[res['Adjusted P-value'] < FDR_THRESHOLD].copy()
sig['Top or Bottom'] = sig['Top or Bottom'].map({'top': 'top', 'bot': 'bottom'})
out = sig[['Gene Set Collection', 'MCPC', 'Top or Bottom', 'Term', 'Overlap',
           'P-value', 'Adjusted P-value', 'Odds Ratio', 'Genes']].sort_values(['MCPC', 'Adjusted P-value'])
out.to_csv(DIR / 'significant_genesets.csv', index=False)
print(f'{len(out)} gene sets with FDR < {FDR_THRESHOLD} across {out.MCPC.nunique()} MCPCs')
