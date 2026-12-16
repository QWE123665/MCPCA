"""Reshape the significant gene-set table written by luca.ipynb (Table S2: 251 terms
for MCPC8 of the rank-12 decomposition) into one row of
terms per direction, gsai_input_terms.csv, the input of the LLM labelling scripts."""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

df = pd.read_csv(ROOT / 'results' / 'luca_significant_genesets.csv')
df = df.sort_values('Adjusted P-value')

rows = []
for direction in ['top', 'bottom']:
    sub = df[df['Top or Bottom'] == direction]
    terms = [f"{r['Term']} ({r['Gene Set Collection']}, FDR={r['Adjusted P-value']:.2e})"
             for _, r in sub.iterrows()]
    rows.append(dict(id=f'mcpc8_{direction}', component='MCPC8', direction=direction,
                      n_terms=len(terms), Terms=' | '.join(terms)))

out = pd.DataFrame(rows)
out.to_csv(HERE / 'gsai_input_terms.csv', index=False)
print(out[['id', 'direction', 'n_terms']].to_string(index=False))
print('Saved', HERE / 'gsai_input_terms.csv')
