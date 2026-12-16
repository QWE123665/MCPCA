"""Gene-set enrichment of both poles of every MCPC (Enrichr via gseapy).

Input : ../results/gene_loadings.pkl (rows MCPC1..32, z-scored gene loadings; from tcga.ipynb).
Method: the 200 highest (pole A, 'top') and 200 lowest (pole B, 'bot') genes per MCPC, tested against
        GO_Biological_Process_2025, CellMarker_2024 and MSigDB_Hallmark_2020 with no cutoff
        (filter_significant_genesets.py applies FDR < 0.001).
Output: ../results/enrichment/enrichr_results.pkl (index: library, MCPC, pole, row).
Queries the Enrichr web service; takes about 30 minutes.
"""
import time
from pathlib import Path

import gseapy as gp
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'results' / 'enrichment'
LIBRARIES = ['GO_Biological_Process_2025', 'CellMarker_2024', 'MSigDB_Hallmark_2020']
N_GENES = 200

loadings = pd.read_pickle(HERE.parent / 'results' / 'gene_loadings.pkl')
assert list(loadings.index) == list(range(1, 33))
assert all(lib in gp.get_library_name() for lib in LIBRARIES)
OUT.mkdir(parents=True, exist_ok=True)


def enrichr(genes, library, retries=8, delay=10):
    for attempt in range(retries):
        try:
            return gp.enrichr(gene_list=genes, gene_sets=library, cutoff=1, no_plot=True).results.copy()
        except Exception as e:
            if attempt == retries - 1:
                raise
            print(f'    retry {attempt + 1}/{retries} after error ({e})', flush=True)
            time.sleep(delay * (attempt + 1))


t0 = time.time()
res = {}
for k in loadings.index:
    ranked = loadings.loc[k].sort_values()
    for pole, genes in [('bot', ranked.index[:N_GENES]), ('top', ranked.index[-N_GENES:])]:
        for lib in LIBRARIES:
            time.sleep(4)
            res[lib, k, pole] = enrichr(list(genes), lib)
    print(f'MCPC{k} done, {time.time() - t0:.0f}s', flush=True)

pd.concat(res).to_pickle(OUT / 'enrichr_results.pkl')
