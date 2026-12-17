"""Merge the Sonnet, Haiku and Codex label tables into the consensus label of each MCPC pole
-> tcga_mcpc32_consensus_labels.csv (Supplementary Table S3, Supplementary Figure SI-3).

The consensus labels in SYNTHESIS are written by hand from the three models' names and analyses.
Each pole is classified as 'unanimous' (same biological theme, confidence may differ),
'majority' (two agree; the dissent is recorded in the note) or 'split' (no agreement).
mean_score is the mean of the three model scores. Ids use MCPC numbers 1-32.
"""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

sonnet = pd.read_csv(ROOT / 'claude/tcga_mcpc32_claude_sonnet_labels.csv')
haiku = pd.read_csv(ROOT / 'claude/tcga_mcpc32_claude_haiku_labels.csv')
codex = pd.read_csv(ROOT / 'codex/tcga_mcpc32_codex_labels.csv')

sonnet = sonnet.rename(columns={'claude_sonnet_Name': 'sonnet_Name', 'claude_sonnet_Score': 'sonnet_Score'})
haiku = haiku.rename(columns={'claude_haiku_Name': 'haiku_Name', 'claude_haiku_Score': 'haiku_Score'})

merged = (sonnet[['id', 'MCPC', 'direction', 'n_terms', 'sonnet_Name', 'sonnet_Score']]
          .merge(haiku[['id', 'haiku_Name', 'haiku_Score']], on='id', validate='one_to_one')
          .merge(codex[['id', 'codex_Name', 'codex_Score']], on='id', validate='one_to_one')
          .set_index('id'))
assert len(merged) == len(sonnet)

# id -> (consensus_label, agreement, note)
SYNTHESIS = {
    '1_bottom': ('B-cell / lymphocyte activation', 'unanimous', 'scores 0.30-0.67; Sonnet adds a fibroblast-stromal component'),
    '1_top': ("Mitotic proliferation in basal-type epithelium", "unanimous", ""),
    '2_bottom': ("Mitochondrial oxidative phosphorylation", "unanimous", ""),
    '3_bottom': ("Neuronal / neuroendocrine developmental differentiation", "unanimous", "low-to-moderate scores (0.20-0.55)"),
    '3_top': ("Pan-leukocyte immune infiltration with antigen presentation", "unanimous", ""),
    '4_bottom': ("Mitotic cell division (spindle assembly, chromosome segregation)", "unanimous", "all three >=0.92"),
    '4_top': ("Retinoid metabolism in differentiating epithelium", "unanimous", "wide confidence spread (0.40-0.77)"),
    '5_top': ("Ribosome biogenesis and translation", "unanimous", ""),
    '6_bottom': ("Interferon response / MHC-I antigen presentation", "unanimous", ""),
    '6_top': ('No coherent process (single enterocyte-identity term)', 'majority', 'single-term pole; Sonnet and Codex judged it no coherent signal (0.00); Haiku labels it enterocyte identity (0.10)'),
    '7_top': ("Ribosome biogenesis and translation", "unanimous", ""),
    '8_top': ("Pancreatic exocrine secretion (zymogen activation)", "unanimous", "Sonnet adds endocrine hormone secretion"),
    '9_bottom': ("Stromal ECM remodeling / EMT", "unanimous", ""),
    '9_top': ('Retinoid and fatty-acid metabolism in differentiating epithelium', 'unanimous', ''),
    '10_bottom': ("Basal/squamous epithelial differentiation and keratinization", "unanimous", ""),
    '10_top': ("Intestinal epithelial secretory-absorptive identity", "unanimous", ""),
    '11_bottom': ("Epidermal keratinocyte differentiation and skin barrier", "unanimous", ""),
    '12_bottom': ("Meiotic / germ-cell gene program (very low confidence)", "majority", "single-term pole; Sonnet judged it no coherent signal (0.00); Haiku 0.05, Codex 0.30"),
    '12_top': ('Basal/epidermal epithelial identity with keratinization', 'unanimous', 'wide confidence spread (0.40-0.70); Sonnet adds mesenchymal/myoepithelial features'),
    '13_bottom': ("Basal/airway epithelial differentiation with ECM remodeling and EMT", "unanimous", "wide confidence spread (0.45-0.84)"),
    '13_top': ("Neuroendocrine differentiation and regulated synaptic/hormone secretion", "unanimous", ""),
    '14_bottom': ("Motile ciliogenesis (airway ciliated epithelium)", "unanimous", ""),
    '14_top': ('No coherent process (amino-acid transport terms)', 'majority', 'Sonnet (0.05) and Codex (0.00) judged it no coherent signal; Haiku labels it amino-acid transport (0.20)'),
    '15_bottom': ("Fibroblast ECM / collagen remodeling (EMT)", "unanimous", ""),
    '15_top': ("Proximal-tubule organic-anion / urate transport", "unanimous", ""),
    '16_bottom': ("Fibroblast / stromal cell identity (low confidence)", "unanimous", "scores 0.20-0.51"),
    '16_top': ("Specialised ion-transporting epithelium (ionocyte / intercalated cell)", "unanimous", "wide confidence spread (0.20-0.65)"),
    '17_bottom': ("Bitter-taste receptor detection", "unanimous", "scores 0.43-0.55; likely a gene-family cluster rather than a process"),
    '17_top': ("MYC/mTORC1-driven ribosome biogenesis and translation", "unanimous", ""),
    '18_bottom': ('Olfactory receptor detection (low confidence)', 'unanimous', 'scores 0.15-0.40'),
    '18_top': ('Glial (astroglial) cell identity', 'unanimous', 'wide confidence spread (0.35-0.88); Sonnet and Haiku add a protein-synthesis component, Sonnet a myeloid one'),
    '19_bottom': ("mTORC1-driven anabolic growth with sterol/cholesterol biosynthesis", "unanimous", "wide confidence spread (0.45-0.90)"),
    '19_top': ("No coherent process (positive regulation of receptor activity)", "unanimous", "all three score low (0.10-0.24)"),
    '20_bottom': ("T-cell identity, activation and differentiation", "unanimous", ""),
    '20_top': ("Mesenchymal / EMT developmental signature (low confidence)", "unanimous", "scores 0.10-0.32"),
    '21_bottom': ("Epithelial / endodermal progenitor differentiation", "unanimous", "wide confidence spread (0.45-0.75)"),
    '21_top': ("Germ-cell development and gametogenesis (piRNA program)", "unanimous", ""),
    '22_bottom': ("Metal-ion transport (low confidence)", "unanimous", "scores 0.10-0.20"),
    '22_top': ('Stromal/ECM remodeling with epithelial antimicrobial and inflammatory components', 'unanimous', 'wide confidence spread (0.45-0.88)'),
    '23_bottom': ("Luminal epithelial differentiation with lipid metabolism", "unanimous", "scores 0.40-0.68"),
    '23_top': ("Macrophage-driven inflammatory cytokine/chemokine signalling", "unanimous", ""),
    '24_bottom': ("Hepatocyte lipid, steroid and xenobiotic metabolism", "unanimous", ""),
    '24_top': ("Ductal/glandular epithelial identity with extracellular-structure organization", "unanimous", "wide confidence spread (0.40-0.78)"),
    '25_top': ("Cytotoxic T and NK lymphocyte activation", "unanimous", ""),
    '26_bottom': ("T- and B-lymphocyte adaptive immune signature", "unanimous", ""),
    '26_top': ("EMT-associated remodeling (low confidence)", "unanimous", "scores 0.10-0.28"),
    '27_bottom': ("Epithelial differentiation with tight-junction and keratin organization", "unanimous", ""),
    '27_top': ("Striated-muscle differentiation and sarcomere contraction", "unanimous", ""),
    '28_bottom': ("Pluripotent / embryonic stem-cell and germ-cell identity", "unanimous", "wide confidence spread (0.60-0.88)"),
    '28_top': ("Basal epithelial identity with keratin intermediate filaments", "unanimous", "scores 0.35-0.65"),
    '29_bottom': ("Smooth-muscle / myofibroblast contractility", "unanimous", ""),
    '29_top': ("Fibroblast ECM and collagen production", "unanimous", ""),
    '30_bottom': ('Macrophage MHC-II antigen presentation', 'unanimous', 'Sonnet also mentions a mitotic component'),
    '30_top': ("Neuronal synaptic transmission and neurotransmitter release", "unanimous", ""),
    '31_bottom': ('Mixed leukocyte (myeloid / T-cell) markers (very low confidence)', 'majority', 'Codex judged it no coherent signal (0.00); Sonnet 0.15, Haiku 0.15 (adds intestinal stem cells)'),
    '31_top': ("Cholesterol homeostasis (low confidence)", "unanimous", "scores 0.10-0.28"),
    '32_bottom': ("Estrogen-responsive secretory epithelial program", "unanimous", ""),
    '32_top': ("Basal/squamous epithelial differentiation with keratin filaments", "unanimous", ""),
}

assert set(SYNTHESIS) == set(merged.index), (set(merged.index) - set(SYNTHESIS), set(SYNTHESIS) - set(merged.index))

rows = []
for rid, (label, agreement, note) in SYNTHESIS.items():
    r = merged.loc[rid]
    mean_score = round((r['sonnet_Score'] + r['haiku_Score'] + r['codex_Score']) / 3, 3)
    rows.append(dict(
        id=rid, MCPC=r['MCPC'], direction=r['direction'], n_terms=r['n_terms'],
        consensus_label=label, agreement=agreement, note=note,
        mean_score=mean_score,
        sonnet_Name=r['sonnet_Name'], sonnet_Score=r['sonnet_Score'],
        haiku_Name=r['haiku_Name'], haiku_Score=r['haiku_Score'],
        codex_Name=r['codex_Name'], codex_Score=r['codex_Score'],
    ))

out = pd.DataFrame(rows)
out.to_csv(HERE / 'tcga_mcpc32_consensus_labels.csv', index=False)
print(out['agreement'].value_counts())
print('\nSaved:', HERE / 'tcga_mcpc32_consensus_labels.csv')
