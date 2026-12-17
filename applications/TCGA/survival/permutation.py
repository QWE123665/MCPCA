"""Permutation p-values for the median-split log-rank test of MCPC13 (Figure 3D).

Within each cancer, patients are split at the median MCPC13 score. Survival times and event
indicators are shuffled together among the patients of that cancer (10,000 shuffles) and the
log-rank statistic is recomputed. The selection-adjusted p-value compares MCPC13's observed
statistic with the largest statistic over all 32 MCPCs (each split at its own median) per shuffle.

Input : ../results/survival/scores.npz (survival.py).
Output: ../results/survival/logrank_median_permutation.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines.statistics import logrank_test
from scipy.stats import chi2

DIR = Path(__file__).resolve().parent.parent / 'results' / 'survival'
N_PERM = 10000
CANCERS = ['PAAD', 'LUAD', 'HNSC']
d = np.load(DIR / 'scores.npz')
features = list(d['features'])
mcpcs = [features.index(f'MCPC{j}') for j in range(1, 33)]
j13 = 12  # MCPC13 among the 32 MCPCs


class LogRank:
    """Log-rank chi-square statistics for many two-group splits of one cohort at once."""

    def __init__(self, time, event):
        self.order = np.argsort(time, kind='stable')
        t = time[self.order]
        self.event = event[self.order].astype(float)
        self.start = np.r_[0, np.flatnonzero(np.diff(t)) + 1]   # first index of each distinct time
        self.deaths = np.add.reduceat(self.event, self.start)
        self.at_risk = len(t) - self.start
        self.keep = self.deaths > 0

    def chi2(self, G):
        """G: (n, p) 0/1 indicators of group 1, rows in ascending-time order."""
        n1 = G.sum(0) - np.vstack([np.zeros((1, G.shape[1])), np.cumsum(G, 0)])[self.start]
        d1 = np.add.reduceat(G * self.event[:, None], self.start)
        n, dd = self.at_risk[:, None], self.deaths[:, None]
        expected = dd * n1 / n
        var = np.where(n > 1, dd * (n1 / n) * (1 - n1 / n) * (n - dd) / np.maximum(n - 1, 1), 0)
        k = self.keep
        return (d1[k] - expected[k]).sum(0) ** 2 / var[k].sum(0)


rows = []
for i, c in enumerate(CANCERS):
    t, e, X = d[c + '_time'], d[c + '_event'], d[c + '_X'][:, mcpcs]
    lr = LogRank(t, e)
    high = X >= np.median(X, axis=0)
    G = high.astype(float)[lr.order]
    observed = lr.chi2(G)
    x13 = observed[j13]
    h = high[:, j13]
    p_lifelines = logrank_test(t[h], t[~h], e[h], e[~h]).p_value
    rng = np.random.default_rng(11 + i)
    null13, null_max = np.empty(N_PERM), np.empty(N_PERM)
    for b in range(N_PERM):
        s = lr.chi2(G[rng.permutation(len(t))])
        null13[b], null_max[b] = s[j13], s.max()
    rows.append({'cancer': c, 'logrank_p': p_lifelines, 'logrank_p_check': chi2.sf(x13, 1),
                 'perm_p_MCPC13': (1 + (null13 >= x13).sum()) / (N_PERM + 1),
                 'perm_p_adj_32_MCPCs': (1 + (null_max >= x13).sum()) / (N_PERM + 1),
                 'rank_of_MCPC13_among_32': int((observed > x13).sum() + 1)})
res = pd.DataFrame(rows)
res.to_csv(DIR / 'logrank_median_permutation.csv', index=False)
print(res.round(5).to_string(index=False))
