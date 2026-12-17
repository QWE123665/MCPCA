#!/usr/bin/env python3
"""Turn the significant gene sets (Supplementary Table S2) into one GSAI input row per MCPC pole.

Each row lists the pole's significant terms from all three libraries (GO Biological Process,
CellMarker, MSigDB Hallmark), sorted by FDR and written as "Term (Library, FDR=x.xe-xx)",
joined by " | ". These term lists take the place of the gene lists in the GSAI prompts.

Input : ../results/enrichment/significant_genesets.csv
Output: gsai_input_terms.csv (id "<MCPC>_<top|bottom>", MCPC, direction, n_terms, Terms)
"""
import pandas as pd

from pathlib import Path

HERE = Path(__file__).resolve().parent
sig = pd.read_csv(HERE.parent / 'results' / 'enrichment' / 'significant_genesets.csv')

LIB_ABBREV = {
    'GO_Biological_Process_2025': 'GO',
    'CellMarker_2024': 'CellMarker',
    'MSigDB_Hallmark_2020': 'Hallmark',
}

rows = []
for (mcpc, direction), sub in sig.groupby(['MCPC', 'Top or Bottom']):
    sub = sub.sort_values('Adjusted P-value')
    terms = [
        f"{r.Term} ({LIB_ABBREV.get(r._1, r._1)}, FDR={r._2:.1e})"
        for r in sub[['Term', 'Gene Set Collection', 'Adjusted P-value']]
        .rename(columns={'Gene Set Collection': '_1', 'Adjusted P-value': '_2'})
        .itertuples(index=False)
    ]
    rows.append(dict(
        id=f"{mcpc}_{direction}",
        MCPC=mcpc,
        direction=direction,
        n_terms=len(terms),
        Terms=' | '.join(terms),
    ))

out = pd.DataFrame(rows).sort_values(['MCPC', 'direction'])
out.to_csv(HERE / 'gsai_input_terms.csv', index=False)
print(f"wrote gsai_input_terms.csv ({len(out)} rows, one per MCPC x direction)")
print(f"terms per row: min={out.n_terms.min()}, median={out.n_terms.median():.0f}, max={out.n_terms.max()}")
