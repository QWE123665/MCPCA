"""Survival analysis of MCPC13 in PAAD, LUAD and HNSC (Figure 3D-G).

Inputs : ../data/ (make_data.py) and ../results/A.npy, B.pkl, sample_scores.pkl (tcga.ipynb).
Outputs in ../results/survival/:
  cohort.csv                 survival cohort: patient, cancer, OS, OS_time, MCPC13 score
  scores.npz                 per cancer: scores of every survival patient on the 100 overall PCs, the
                             100 PAAD-, LUAD- and HNSC-specific PCs and the 32 MCPCs
  cox_univariate.csv         Wald p of a univariate Cox model per score (z-scored) and cancer, BH-adjusted
                             over the 1200 PC tests and the 3 MCPC13 tests
  max_p_by_basis.csv         largest p across the three cancers for every PC (Figure 3F)
  fdr_cutoff.txt             largest p with BH q < 0.05 (dashed line in Figure 3F)
  cosine_MCPC13_vs_PCs.csv   |cosine| of MCPC13 with the first 100 overall and cancer-specific PCs (Figure 3E)
  MCPC13_conditional.csv     likelihood-ratio p of adding MCPC13 to PC46, PAAD-PC5 or both (Figure 3G)
  mcpc_cox_PAAD.csv          univariate Cox Wald p of every MCPC in PAAD, Holm-adjusted over the 32 MCPCs

The survival cohort is every selected tumor of the three cancers that has an expression profile and
overall-survival data in the TCGA-CDR table. Cancer-specific PCAs are fitted to all measured primary
tumors of each cancer.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from scipy.stats import chi2
from sklearn.decomposition import PCA
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent
DATA, RES = HERE.parent / 'data', HERE.parent / 'results'
OUT = RES / 'survival'
OUT.mkdir(parents=True, exist_ok=True)
CANCERS = {'PAAD': 'pancreatic adenocarcinoma', 'LUAD': 'lung adenocarcinoma',
           'HNSC': 'head & neck squamous cell carcinoma'}
FACTOR, N_PC = 13, 100

# ---- cohort
sample_ids = np.load(DATA / 'sample_ids.npy')
X_pc = pd.DataFrame(np.load(DATA / 'X_pc.npy'), index=sample_ids)
cancer_of_sample = pd.Series(np.load(DATA / 'X_pc_groups.npy', allow_pickle=True), index=sample_ids)
scores = pd.read_pickle(RES / 'sample_scores.pkl')
A = np.load(RES / 'A.npy')
expr = np.load(DATA / 'survival_expression.npz', allow_pickle=True)
measured = pd.Index(expr['patients'])
E = pd.DataFrame(expr['X'], index=measured)
surv = pd.read_table(DATA / 'raw' / 'Survival_SupplementalTable_S1_20171025_xena_sp', index_col='sample')

abbrev = {v: k for k, v in CANCERS.items()}
cohort = pd.DataFrame({'cancer': cancer_of_sample.map(abbrev), 'MCPC13': scores[FACTOR]})
cohort = cohort.join(surv[['OS', 'OS.time']].rename(columns={'OS.time': 'OS_time'}))
cohort = cohort[cohort.cancer.notna() & cohort.index.isin(measured)].dropna(subset=['OS', 'OS_time'])
cohort = cohort[cohort.OS_time >= 0]
cohort.rename_axis('patient').to_csv(OUT / 'cohort.csv')
print(cohort.groupby('cancer').agg(n=('OS', 'size'), events=('OS', 'sum')).loc[list(CANCERS)].to_string())

# ---- cancer-specific PCAs and scores of every survival patient on every basis
local = {}
for c, name in CANCERS.items():
    fit_ids = measured[cancer_of_sample.reindex(measured).eq(name).values]
    local[c] = PCA(n_components=N_PC, svd_solver='full', random_state=418).fit(E.loc[fit_ids].values)
BASES = ['Overall'] + list(CANCERS)
S, cohorts = {}, {}
for c in CANCERS:
    co = cohort[cohort.cancer == c]
    cohorts[c] = co
    S[c] = {'Overall': X_pc.loc[co.index].values[:, :N_PC]}
    for b in CANCERS:
        S[c][b] = local[b].transform(E.loc[co.index].values)
features = [f'{b}_PC{k + 1}' for b in BASES for k in range(N_PC)] + [f'MCPC{j}' for j in scores.columns]
np.savez(OUT / 'scores.npz', features=np.array(features),
         **{f'{c}_X': np.hstack([S[c][b] for b in BASES] + [scores.loc[cohorts[c].index].values])
            for c in CANCERS},
         **{f'{c}_time': cohorts[c].OS_time.values for c in CANCERS},
         **{f'{c}_event': cohorts[c].OS.values for c in CANCERS},
         **{f'{c}_patients': cohorts[c].index.values.astype(str) for c in CANCERS})


# ---- univariate Cox of every score
def zscore(x):
    return (x - x.mean()) / x.std(ddof=0)


def cox(df, cols):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return CoxPHFitter().fit(df[['time', 'OS'] + cols], 'time', 'OS')


def univariate(c, values):
    df = pd.DataFrame({'time': cohorts[c].OS_time.values, 'OS': cohorts[c].OS.values, 'z': zscore(values)})
    s = cox(df, ['z']).summary.loc['z']
    return s['p'], s['exp(coef)'], s['exp(coef) lower 95%'], s['exp(coef) upper 95%']


rows = []
for c in CANCERS:
    for b in BASES:
        for k in range(N_PC):
            rows.append((c, b, k + 1, *univariate(c, S[c][b][:, k])))
    rows.append((c, 'MCPC13', np.nan, *univariate(c, cohorts[c].MCPC13.values)))
cox_all = pd.DataFrame(rows, columns=['cancer', 'basis', 'pc_rank', 'p', 'HR', 'CI_low', 'CI_high'])
cox_all['BH_q'] = multipletests(cox_all.p, method='fdr_bh')[1]
cox_all.to_csv(OUT / 'cox_univariate.csv', index=False)
cutoff = cox_all.loc[cox_all.BH_q < .05, 'p'].max()
(OUT / 'fdr_cutoff.txt').write_text(f'{float(cutoff)!r}\n')

pcs = cox_all[cox_all.basis != 'MCPC13']
max_p = pcs.groupby(['basis', 'pc_rank']).p.max().rename('max_p').reset_index()
max_p['significant_in_all_three'] = max_p.max_p <= cutoff
max_p.to_csv(OUT / 'max_p_by_basis.csv', index=False)
print('FDR cutoff p =', cutoff)
print(max_p[max_p.significant_in_all_three].to_string(index=False))
print(cox_all[cox_all.basis == 'MCPC13'][['cancer', 'p', 'HR']].to_string(index=False))

# ---- cosine of MCPC13 (gene space) with overall and cancer-specific PCs
components = np.load(DATA / 'pca_components.npy', mmap_mode='r')
col = list(scores.columns).index(FACTOR)
v = A[:, col] @ components
v = v / np.linalg.norm(v)
cos = pd.DataFrame({'pc_rank': np.arange(1, N_PC + 1),
                    'Overall': np.abs(components[:N_PC] @ v),
                    **{c: np.abs(local[c].components_ @ v) for c in CANCERS}})
cos.to_csv(OUT / 'cosine_MCPC13_vs_PCs.csv', index=False)
print('cosine with PC46 = %.3f, with PAAD-PC5 = %.3f' % (cos.Overall[45], cos.PAAD[4]))

# ---- MCPC13 beyond PC46 and PAAD-PC5 (likelihood-ratio tests)
lr = lambda full, base: chi2.sf(max(0, 2 * (full.log_likelihood_ - base.log_likelihood_)), 1)
rows = []
for c in CANCERS:
    df = pd.DataFrame({'time': cohorts[c].OS_time.values, 'OS': cohorts[c].OS.values,
                       'MCPC13': zscore(cohorts[c].MCPC13.values), 'PC46': zscore(S[c]['Overall'][:, 45]),
                       'PAADPC5': zscore(S[c]['PAAD'][:, 4])})
    rows.append({'cancer': c,
                 'adjusted_for_PC46': lr(cox(df, ['MCPC13', 'PC46']), cox(df, ['PC46'])),
                 'adjusted_for_PAADPC5': lr(cox(df, ['MCPC13', 'PAADPC5']), cox(df, ['PAADPC5'])),
                 'adjusted_for_both': lr(cox(df, ['MCPC13', 'PC46', 'PAADPC5']), cox(df, ['PC46', 'PAADPC5']))})
cond = pd.DataFrame(rows)
cond.to_csv(OUT / 'MCPC13_conditional.csv', index=False)
print(cond.round(4).to_string(index=False))

# ---- every MCPC in PAAD, Holm-adjusted over the 32 MCPCs
paad = cohorts['PAAD']
mc = pd.DataFrame([(j, *univariate('PAAD', scores.loc[paad.index, j].values)) for j in scores.columns],
                  columns=['MCPC', 'p', 'HR', 'CI_low', 'CI_high'])
mc['Holm_p'] = multipletests(mc.p, method='holm')[1]
mc.to_csv(OUT / 'mcpc_cox_PAAD.csv', index=False)
print('MCPCs with Holm p < 0.05 in PAAD:', mc.loc[mc.Holm_p < .05, 'MCPC'].tolist())
