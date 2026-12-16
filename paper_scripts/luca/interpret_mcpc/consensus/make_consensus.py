"""Merge the Sonnet, Haiku and Codex label tables into the consensus label of each pole
-> luca_mcpc8_consensus_labels.csv.

The consensus labels in SYNTHESIS are written by hand from the three models' names and
analyses; they are the pole interpretations of MCPC8 used in the paper (abstract and
section 3.5.2). The script puts them next to each model's name and score and the mean score.
"""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

sonnet = pd.read_csv(ROOT / 'claude/luca_mcpc8_claude_sonnet_labels.csv')
haiku = pd.read_csv(ROOT / 'claude/luca_mcpc8_claude_haiku_labels.csv')
codex = pd.read_csv(ROOT / 'codex/luca_mcpc8_codex_labels.csv')

sonnet = sonnet.rename(columns={'claude_sonnet_Name': 'sonnet_Name', 'claude_sonnet_Score': 'sonnet_Score'})
haiku = haiku.rename(columns={'claude_haiku_Name': 'haiku_Name', 'claude_haiku_Score': 'haiku_Score'})
codex = codex.rename(columns={'codex_Name': 'codex_Name', 'codex_Score': 'codex_Score'})

merged = (sonnet[['id', 'component', 'direction', 'n_terms', 'sonnet_Name', 'sonnet_Score']]
          .merge(haiku[['id', 'haiku_Name', 'haiku_Score']], on='id', validate='one_to_one')
          .merge(codex[['id', 'codex_Name', 'codex_Score']], on='id', validate='one_to_one'))

# Synthesis: all three models independently found the same two themes on each pole
# (unanimous on content, divergent only on which to name primary / how confident to be).
# Consensus label integrates both themes rather than picking one model's framing.
SYNTHESIS = {
    'mcpc8_top': (
        "Inflammatory/NF-kB stress response coupled with ribosome biogenesis and proteostasis remodeling",
        "unanimous",
        "All 3 models independently found the same two co-occurring modules: TNF-a/NF-kB-driven stress/apoptosis/proteostasis "
        "(single strongest term, FDR=9.06e-55) and ribosome biogenesis/translation (Myc targets, mTORC1). They differ on "
        "emphasis -- Sonnet and Codex lead with the stress/inflammatory module (grounded in its extreme single-term "
        "significance), Haiku leads with the translation module (grounded in term-count share) -- but no model's reading "
        "contradicts another's; this is the same underlying biology read from two angles."
    ),
    'mcpc8_bottom': (
        "Differentiated epithelial identity with cell-matrix adhesion and EMT-associated remodeling",
        "unanimous",
        "All 3 models independently found pan-organ epithelial-identity markers (CellMarker) plus adhesion/junction "
        "machinery (Apical Junction, integrin signaling, actin organization) as the dominant pole. All three also "
        "separately flagged a secondary EMT/migration undertone (EMT hallmark, PI3K/AKT/mTOR, fibroblast/stromal markers) "
        "without calling it dominant -- the strongest single term (Apical Junction, FDR=7.2e-11) marks intact junctions, "
        "so the adhesion machinery here reads as remodeling alongside a still-epithelial identity, not completed EMT."
    ),
}

rows = []
for rid, (label, agreement, note) in SYNTHESIS.items():
    r = merged.set_index('id').loc[rid]
    mean_score = round((r['sonnet_Score'] + r['haiku_Score'] + r['codex_Score']) / 3, 3)
    rows.append(dict(
        id=rid, component=r['component'], direction=r['direction'], n_terms=r['n_terms'],
        consensus_label=label, agreement=agreement, note=note, mean_score=mean_score,
        sonnet_Name=r['sonnet_Name'], sonnet_Score=r['sonnet_Score'],
        haiku_Name=r['haiku_Name'], haiku_Score=r['haiku_Score'],
        codex_Name=r['codex_Name'], codex_Score=r['codex_Score'],
    ))

out = pd.DataFrame(rows)
out.to_csv(HERE / 'luca_mcpc8_consensus_labels.csv', index=False)
print(out[['id', 'consensus_label', 'agreement', 'mean_score']].to_string(index=False))
print('\nSaved', HERE / 'luca_mcpc8_consensus_labels.csv')
