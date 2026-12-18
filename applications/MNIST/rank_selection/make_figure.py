"""Robustness curve of MNIST with the selected rank (SI figure "Robustness-based rank selection", panel a).

S(r; tau) = min over criteria of mean [min(Ascore / tau, 1)]^3 with tau = 0.90; the selected rank is 18.

usage: python make_figure.py    (reads results/rank_selection.json, writes outputs/rank_selection.png and .pdf)
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))   # the mcpca package in this repository
import mcpca

HERE = Path(__file__).resolve().parent
NAME, PANEL, TAU, CHOSEN = 'MNIST', 'a', 0.90, 18

scores = mcpca.robustness_scores(json.loads((HERE / 'results' / 'rank_selection.json').read_text()), TAU)
ranks = sorted(scores)

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.7,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.facecolor': 'white',
})
fig, ax = plt.subplots(figsize=(3.2, 2.65))
fig.subplots_adjust(left=0.2, right=0.97, bottom=0.205, top=0.80)
ax.axvline(CHOSEN, color='#777777', lw=0.9, linestyle=(0, (3, 3)), zorder=1)
ax.plot(ranks, [scores[r] for r in ranks], color='#21618C', lw=1.55, marker='o', ms=2.5, markeredgewidth=0, zorder=3)
ax.scatter([CHOSEN], [scores[CHOSEN]], color='#C44E2B', s=34, edgecolor='white', linewidth=0.65, zorder=4)
ax.set_title(NAME + '   |   ' + r'$\tau=' + f'{TAU:.2f}' + r'$, $r=' + f'{CHOSEN}' + '$', loc='left', pad=9)
ax.text(-0.25, 1.12, PANEL, transform=ax.transAxes, fontweight='bold', fontsize=11, va='top')
ax.set_ylim(0, 1.045)
ax.set_yticks(np.linspace(0, 1, 6))
ax.set_xlim(min(ranks) - 0.4, max(ranks) + 0.4)
ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
ax.tick_params(direction='out', length=3, width=0.65)
ax.grid(axis='y', color='#E6E6E6', lw=0.55, zorder=0)
ax.set_axisbelow(True)
ax.set_xlabel('Rank $r$')
ax.set_ylabel('Robustness score')
(HERE / 'outputs').mkdir(exist_ok=True)
for ext in ('png', 'pdf'):
    fig.savefig(HERE / 'outputs' / f'rank_selection.{ext}', dpi=450)
print(f'{NAME}: rank {CHOSEN}, robustness {scores[CHOSEN]:.3f} at tau={TAU:.2f}')
