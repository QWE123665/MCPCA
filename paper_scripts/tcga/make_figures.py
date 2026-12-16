"""Figure 3 panels B-G, Supplementary Figure SI-3 and the TCGA part of SI-7 (panel B).

Reads results/ (tcga.ipynb, survival/, interpret_mcpc/, coarse/coarse.ipynb) and writes to outputs/:

  fig3B_context_loadings.{png,pdf}   context loadings of the 32 MCPCs, scaled to each MCPC's maximum
  fig3C_MCPC13_violin.{svg,pdf,png}  MCPC13 scores in the five cancer types with the largest MCPC13 loadings
  fig3D_KM_median_split.{png,pdf}    Kaplan-Meier curves above/below the median MCPC13 score
  fig3E_cosine.{png,pdf}             |cosine| of MCPC13 with the first 100 overall and cancer-specific PCs
  fig3F_max_p.{png,pdf}              largest Cox p across PAAD, LUAD, HNSC for every PC
  fig3G_conditional.{png,pdf}        likelihood-ratio p of MCPC13 beyond PC46 and PAAD-PC5
  figSI3_mcpc_labels.{png,pdf}       context loadings with the consensus pole labels
  figSI7B_coarse.{png,pdf}           organ-level decomposition and its correspondence with the 32 MCPCs

In the paper, panels 3B, 3D-G and SI-7B are redrawn as native PowerPoint shapes from these values.
"""
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lifelines import KaplanMeierFitter
from matplotlib.patches import Rectangle
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist

HERE = Path(__file__).resolve().parent
DATA, RES, OUT = HERE / 'data', HERE / 'results', HERE / 'outputs'
SURV = RES / 'survival'
OUT.mkdir(exist_ok=True)

ABBREV = {
    'adrenocortical cancer': 'ACC', 'bladder urothelial carcinoma': 'BLCA',
    'brain lower grade glioma': 'LGG', 'breast invasive carcinoma': 'BRCA',
    'cervical & endocervical cancer': 'CESC', 'colon adenocarcinoma': 'COAD',
    'esophageal carcinoma': 'ESCA', 'glioblastoma multiforme': 'GBM',
    'head & neck squamous cell carcinoma': 'HNSC', 'kidney chromophobe': 'KICH',
    'kidney clear cell carcinoma': 'KIRC', 'kidney papillary cell carcinoma': 'KIRP',
    'liver hepatocellular carcinoma': 'LIHC', 'lung adenocarcinoma': 'LUAD',
    'lung squamous cell carcinoma': 'LUSC', 'mesothelioma': 'MESO',
    'ovarian serous cystadenocarcinoma': 'OV', 'pancreatic adenocarcinoma': 'PAAD',
    'pheochromocytoma & paraganglioma': 'PCPG', 'prostate adenocarcinoma': 'PRAD',
    'rectum adenocarcinoma': 'READ', 'sarcoma': 'SARC',
    'skin cutaneous melanoma': 'SKCM', 'stomach adenocarcinoma': 'STAD',
    'testicular germ cell tumor': 'TGCT', 'thymoma': 'THYM',
    'thyroid carcinoma': 'THCA', 'uterine carcinosarcoma': 'UCS',
    'uterine corpus endometrioid carcinoma': 'UCEC', 'uveal melanoma': 'UVM',
}
GROUP_COLOR = {'broad': '#2a78d6', 'shared': '#eda100', 'organ-specific': '#1baf7a'}
BASIS_COLOR = {'Overall': '#4C78A8', 'PAAD': '#F58518', 'LUAD': '#54A24B', 'HNSC': '#B279A2'}
BASIS_LABEL = {'Overall': 'Overall PCs', 'PAAD': 'PAAD-specific PCs', 'LUAD': 'LUAD-specific PCs',
               'HNSC': 'HNSC-specific PCs'}
BASIS_MARKER = {'Overall': 'o', 'PAAD': 'D', 'LUAD': 'D', 'HNSC': 'D'}
BASIS_ORDER = ['Overall', 'HNSC', 'LUAD', 'PAAD']

B = pd.read_pickle(RES / 'B.pkl')
factor_order = pd.read_csv(RES / 'factor_order.csv')
group_of = dict(zip(factor_order.factor, factor_order.category))
cancer_rows = B.index[leaves_list(linkage(pdist(B.values, metric='correlation'), method='average'))]
B_norm = B / B.max(axis=0)


def save(fig, name, exts=('png', 'pdf'), **kw):
    for ext in exts:
        fig.savefig(OUT / f'{name}.{ext}', **kw)
    plt.close(fig)


def fig3B():
    plt.rcParams.update(plt.rcParamsDefault)
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(7.5, 5))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.4, 30], hspace=0.02)
    ax_g, ax = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    ax.imshow(B_norm.loc[cancer_rows].values, cmap='Reds', vmin=-0.1, vmax=0.6, aspect='auto')
    ax.set_xticks(range(B.shape[1]), B.columns)
    ax.set_yticks(range(len(cancer_rows)), cancer_rows)
    ax.yaxis.tick_right()
    ax.tick_params(length=0)
    for k, f in enumerate(B.columns):
        ax_g.add_patch(Rectangle((k - 0.5, 0), 1, 1, color=GROUP_COLOR[group_of[f]], lw=0))
    ax_g.set(xlim=(-0.5, B.shape[1] - 0.5), ylim=(0, 1))
    ax_g.axis('off')
    save(fig, 'fig3B_context_loadings', dpi=300, bbox_inches='tight')


def fig3C():
    plt.rcParams.update(plt.rcParamsDefault)
    scores = pd.read_pickle(RES / 'sample_scores.pkl')
    cancer = pd.Series(np.load(DATA / 'X_pc_groups.npy', allow_pickle=True), index=scores.index)
    order = ['PAAD', 'ACC', 'BLCA', 'HNSC', 'LUAD']
    df = pd.DataFrame({'cancer': cancer.map(ABBREV), 'score': scores[13]})
    df = df[df.cancer.isin(order)]
    palette = dict(zip(order, ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#17becf']))
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 10, 'axes.linewidth': .7, 'pdf.fonttype': 42,
                         'svg.fonttype': 'none'})
    fig, ax = plt.subplots(figsize=(3.05, 3.05))
    sns.violinplot(data=df, y='cancer', x='score', order=order, hue='cancer', hue_order=order, palette=palette,
                   legend=False, dodge=False, orient='h', inner='box', cut=2, linewidth=.7,
                   density_norm='width', ax=ax)
    ax.set(xlabel='MCPC13 score', ylabel='')
    ax.set_xticks([0, 150, 300])
    ax.tick_params(axis='both', length=2, labelsize=10)
    sns.despine(ax=ax)
    fig.tight_layout(pad=.3)
    save(fig, 'fig3C_MCPC13_violin', exts=('pdf', 'svg', 'png'), dpi=600, bbox_inches='tight',
         pad_inches=.035, facecolor='white')


def fmt_p(p):
    return f'{p:.4f}' if p >= 1e-3 else f'{p:.1e}'.replace('e-0', 'e-')


def fig3D():
    plt.rcParams.update(plt.rcParamsDefault)
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 11, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    cohort = pd.read_csv(SURV / 'cohort.csv')
    cox = pd.read_csv(SURV / 'cox_univariate.csv')
    cox = cox[cox.basis == 'MCPC13'].set_index('cancer')
    perm = pd.read_csv(SURV / 'logrank_median_permutation.csv').set_index('cancer')
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, c in zip(axes, ['PAAD', 'LUAD', 'HNSC']):
        x = cohort[cohort.cancer == c]
        high = x.MCPC13 >= x.MCPC13.median()
        for mask, name, color in [(high, 'Above median', '#337ab7'), (~high, 'Below median', '#d62728')]:
            KaplanMeierFitter().fit(x.loc[mask, 'OS_time'], x.loc[mask, 'OS'], label=name).plot_survival_function(
                ax=ax, ci_show=False, show_censors=True, censor_styles={'marker': '+', 'ms': 3.5, 'mew': .7},
                color=color, lw=1.8)
        ax.set(title=c, xlabel='Time (days)', ylabel='Survival probability', xlim=(0, 3650), ylim=(0, 1.035))
        ax.set_xticks([0, 1500, 3000])
        ax.set_yticks([0, .5, 1])
        ax.legend(frameon=False, loc='lower left', fontsize=9)
        ax.text(.98, .97, f'Cox p = {fmt_p(cox.loc[c, "p"])}  |  Perm. p = {fmt_p(perm.loc[c, "perm_p_MCPC13"])}',
                transform=ax.transAxes, ha='right', va='top', fontsize=9)
    fig.subplots_adjust(left=.06, right=.985, top=.88, bottom=.15, wspace=.28)
    save(fig, 'fig3D_KM_median_split', dpi=250)


def fig3EFG():
    plt.rcParams.update(plt.rcParamsDefault)
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 11, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    cos = pd.read_csv(SURV / 'cosine_MCPC13_vs_PCs.csv')
    M = pd.read_csv(SURV / 'max_p_by_basis.csv')
    cut = float((SURV / 'fdr_cutoff.txt').read_text())

    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    for b in BASIS_ORDER:
        ax.scatter(cos.pc_rank, cos[b], s=14, marker=BASIS_MARKER[b], color=BASIS_COLOR[b], label=BASIS_LABEL[b],
                   alpha=.85, edgecolors='none')
    ax.set(xlabel='# PC', ylabel='Cosine similarity', xlim=(-1, 101), ylim=(0, .7))
    ax.set_xticks([0, 50, 100])
    ax.legend(frameon=False, fontsize=8, loc='upper right', handletextpad=.2)
    ax.annotate('PC46', xy=(46, cos.loc[45, 'Overall']), xytext=(52, .14), fontsize=9, fontweight='bold',
                color=BASIS_COLOR['Overall'], arrowprops=dict(arrowstyle='->', color=BASIS_COLOR['Overall']))
    ax.annotate('PAAD-PC5', xy=(5, cos.loc[4, 'PAAD']), xytext=(13, .34), fontsize=9, fontweight='bold',
                color=BASIS_COLOR['PAAD'], arrowprops=dict(arrowstyle='->', color=BASIS_COLOR['PAAD']))
    fig.tight_layout()
    save(fig, 'fig3E_cosine', dpi=250)

    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    for b in BASIS_ORDER:
        d = M[M.basis == b]
        ax.scatter(d.pc_rank, -np.log10(d.max_p), s=14, marker=BASIS_MARKER[b], color=BASIS_COLOR[b], alpha=.8,
                   edgecolors='none', label=BASIS_LABEL[b])
    ax.axhline(-np.log10(cut), color='#777', ls='--', lw=1)
    ax.text(100, -np.log10(cut) + .06, 'FDR cutoff', ha='right', va='bottom', fontsize=9, color='#666')
    for b, k, t in [('Overall', 46, 'PC46'), ('PAAD', 5, 'PAAD-PC5')]:
        y = -np.log10(M[(M.basis == b) & (M.pc_rank == k)].max_p.iloc[0])
        ax.annotate(t, (k, y), xytext=(k + 8, y + (.15 if b == 'Overall' else .3)), fontsize=9, fontweight='bold',
                    color=BASIS_COLOR[b], arrowprops=dict(arrowstyle='-', color=BASIS_COLOR[b]))
    ax.set(xlabel='PC rank', ylabel=r'$p_{\max}$', xlim=(-1, 101), ylim=(0, 4.2))
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_yticks([0, 1, 2, 3, 4], [r'$10^{0}$', r'$10^{-1}$', r'$10^{-2}$', r'$10^{-3}$', r'$10^{-4}$'])
    fig.tight_layout()
    save(fig, 'fig3F_max_p', dpi=250)

    r = pd.read_csv(SURV / 'MCPC13_conditional.csv').set_index('cancer')
    rows = [('PC46', 'adjusted_for_PC46'), ('PAAD-PC5', 'adjusted_for_PAADPC5'),
            ('PC46 + PAAD-PC5', 'adjusted_for_both')]
    fig, ax = plt.subplots(figsize=(5.2, 2.1))
    ax.axis('off')
    T = ax.transAxes
    ax.text(.5, .94, 'MCPC13 beyond', ha='center', va='center', fontsize=13, fontweight='bold', transform=T)
    xs = [.2, .52, .72, .9]
    for x, h in zip(xs, ['Adjusting for', 'PAAD', 'LUAD', 'HNSC']):
        ax.text(x, .74, h, ha='center', va='center', fontsize=11.5, fontweight='bold', transform=T)
    ax.plot([0, 1], [.64, .64], color='#999', lw=.8, transform=T)
    for i, (name, col) in enumerate(rows):
        y = .5 - i * .17
        ax.text(xs[0], y, name, ha='center', va='center', fontsize=11.5, transform=T)
        for x, c in zip(xs[1:], ['PAAD', 'LUAD', 'HNSC']):
            p = r.loc[c, col]
            ax.text(x, y, '<0.0001' if p < 1e-4 else f'{p:.4f}', ha='center', va='center', fontsize=11.5,
                    transform=T)
    save(fig, 'fig3G_conditional', dpi=250, bbox_inches='tight')


def figSI3():
    plt.rcParams.update(plt.rcParamsDefault)
    plt.rcParams['pdf.fonttype'] = 42
    labels = pd.read_csv(HERE / 'interpret_mcpc' / 'consensus' / 'mcpc_rank32_consensus_labels.csv').set_index(
        ['MCPC', 'direction'])
    factors = factor_order.sort_values('factor').factor.tolist()
    mat = B.loc[cancer_rows, factors].T
    norm_mat = mat.values / mat.values.max(axis=1, keepdims=True)
    n_factors, n_types = mat.shape
    wrap = lambda s: '\n'.join(textwrap.wrap(s, width=30)) if isinstance(s, str) else ''
    pole = {d: [wrap(labels.consensus_label.get((f, d), '')) for f in factors] for d in ['top', 'bottom']}

    row_h = col_w = 0.72
    strip_w, gap_w, table_w = 1.3, 0.2, 7.0
    heat_w = n_types * col_w
    fig_h_main, fig_h_key = row_h * n_factors, 1.5
    fig = plt.figure(figsize=(strip_w + heat_w + gap_w + table_w, fig_h_main + fig_h_key))
    outer = fig.add_gridspec(2, 1, height_ratios=[fig_h_main, fig_h_key], hspace=0.06, top=0.98, bottom=0.02)
    gs = outer[0, 0].subgridspec(1, 4, width_ratios=[strip_w, heat_w, gap_w, table_w], wspace=0.0)
    ax_strip = fig.add_subplot(gs[0, 0])
    ax_heat = fig.add_subplot(gs[0, 1], sharey=ax_strip)
    ax_gap = fig.add_subplot(gs[0, 2], sharey=ax_strip)
    ax_gap.axis('off')
    ax_table = fig.add_subplot(gs[0, 3], sharey=ax_strip)

    ax_heat.imshow(norm_mat, cmap='Reds', vmin=-0.1, vmax=0.6, aspect='auto')
    ax_strip.set_xlim(0, 1.6)
    for i, f in enumerate(factors):
        ax_strip.add_patch(Rectangle((0, i - 0.5), 0.35, 1, color=GROUP_COLOR[group_of[f]], linewidth=0))
        ax_strip.text(0.5, i, f'MCPC{f}', fontsize=11, va='center', ha='left', color='#0b0b0b')
    ax_strip.set_xticks([])
    ax_strip.set_yticks([])
    ax_strip.invert_yaxis()
    for spine in ax_strip.spines.values():
        spine.set_visible(False)
    ax_heat.set_xticks(range(n_types))
    ax_heat.set_xticklabels([ABBREV[c] for c in mat.columns], rotation=45, fontsize=12.5, ha='right',
                            rotation_mode='anchor', fontweight='bold')
    ax_heat.set_yticks([])
    ax_heat.tick_params(axis='x', pad=2)
    for spine in ax_heat.spines.values():
        spine.set_visible(False)
    for i in range(n_factors + 1):
        ax_heat.axhline(i - 0.5, color='#fcfcfb', linewidth=1.0)

    ax_table.set_xlim(0, 1)
    ax_table.set_ylim(-0.5, n_factors - 0.5)
    ax_table.invert_yaxis()
    ax_table.axis('off')
    col_a_x, col_b_x = 0.02, 0.52
    ax_table.text(col_a_x, -0.9, 'Pole A (top)', fontsize=12, fontweight='bold', color='#52514e')
    ax_table.text(col_b_x, -0.9, 'Pole B (bottom)', fontsize=12, fontweight='bold', color='#52514e')
    for i in range(n_factors):
        ax_table.axhline(i - 0.5, color='#e1e0d9', linewidth=0.6)
        ax_table.text(col_a_x, i, pole['top'][i], fontsize=10.5, va='center', ha='left', color='#0b0b0b')
        ax_table.text(col_b_x, i, pole['bottom'][i], fontsize=10.5, va='center', ha='left', color='#0b0b0b')
    ax_table.axhline(n_factors - 0.5, color='#e1e0d9', linewidth=0.6)

    ax_key = fig.add_subplot(outer[1, 0])
    ax_key.set_xlim(0, 1)
    ax_key.set_ylim(0, 1)
    ax_key.axis('off')
    ax_key.text(0.015, 0.88, 'Cancer type abbreviations', fontsize=14, fontweight='bold', color='#0b0b0b',
                transform=ax_key.transAxes, va='top')
    full = {c: ('adrenocortical carcinoma' if c == 'adrenocortical cancer' else c) for c in ABBREV}
    items = [f'{ABBREV[c]} = {full[c]}' for c in mat.columns]
    key_text = '\n'.join('   '.join(f'{item:<24}' for item in items[i:i + 5]) for i in range(0, len(items), 5))
    ax_key.text(0.015, 0.68, key_text, fontsize=11, color='#52514e', family='monospace',
                transform=ax_key.transAxes, va='top')
    fig.patch.set_facecolor('#fcfcfb')
    fig.savefig(OUT / 'figSI3_mcpc_labels.png', dpi=170, facecolor='#fcfcfb', bbox_inches='tight', pad_inches=0.15)
    fig.savefig(OUT / 'figSI3_mcpc_labels.pdf', facecolor='#fcfcfb', bbox_inches='tight', pad_inches=0.15)
    plt.close(fig)


def figSI7B():
    plt.rcParams.update(plt.rcParamsDefault)
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 9, 'pdf.fonttype': 42})
    Bc = pd.read_pickle(RES / 'coarse' / 'B.pkl')
    corr = pd.read_csv(RES / 'coarse' / 'correspondence.csv').set_index('factor')
    norm = Bc.div(Bc.max(axis=0), axis=1).T
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(8, 3.6), gridspec_kw={'width_ratios': [10, 4.2], 'wspace': 0.05})
    ax.imshow(norm.values, cmap='Reds', vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(norm.shape[1]), norm.columns, rotation=45, ha='right', rotation_mode='anchor')
    ax.set_yticks(range(len(norm)), norm.index)
    ax.tick_params(length=0)
    ax2.set(xlim=(0, 3), ylim=(len(corr) - 0.5, -0.5))
    ax2.axis('off')
    for j, h in enumerate(['best 1\nfactor R²', 'all 32\nfactors R²', 'best fine\nfactor']):
        ax2.text(j + 0.5, -0.7, h, ha='center', va='bottom', fontsize=8, fontweight='bold')
    for i, r in enumerate(corr.itertuples()):
        for j, v in enumerate([f'{r.best_single_R2:.2f}', f'{r.all_32_R2:.2f}', f'MCPC{r.best_fine_MCPC}']):
            ax2.text(j + 0.5, i, v, ha='center', va='center')
    save(fig, 'figSI7B_coarse', dpi=300, bbox_inches='tight')


if __name__ == '__main__':
    for f in [fig3B, fig3C, fig3D, fig3EFG, figSI3, figSI7B]:
        f()
        print('done', f.__name__)
