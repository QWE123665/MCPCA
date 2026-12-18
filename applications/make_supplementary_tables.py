"""Build Supplementary_Tables.xlsx (Tables S2-S7) from the experiment results.

Table S1 is printed in the SI text; this workbook holds the tables too large for it:
  S2  TCGA: significant Enrichr gene sets per MCPC pole   TCGA/results/enrichment/significant_genesets.csv
  S3  TCGA: LLM labels of the MCPC poles                  TCGA/interpret_mcpc/consensus/tcga_mcpc32_consensus_labels.csv
  S4  LuCA: significant Enrichr gene sets of MCPC8         LuCA/results/luca_significant_genesets.csv
  S5  LuCA: LLM labels of the MCPC8 poles                 LuCA/interpret_mcpc/consensus/luca_mcpc8_consensus_labels.csv
  S6  BERT: sentences with the highest/lowest scores      BERT/outputs/BERT_supplement_tables.xlsx, sheet 1
  S7  BERT: works with the highest/lowest median scores   BERT/outputs/BERT_supplement_tables.xlsx, sheet 2
Run the TCGA, LuCA and BERT pipelines first.

usage: python make_supplementary_tables.py [OUT.xlsx]   (default: ../Supplementary_Tables.xlsx)
"""
import re
import sys
from copy import copy
from pathlib import Path

import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / 'Supplementary_Tables.xlsx'

ENRICHR_NOTE = ('Enrichr (GSEApy) on the 200 highest- (top) and 200 lowest-scoring (bottom) genes of each pole, '
                'against GO Biological Process 2025, CellMarker 2024 and MSigDB Hallmark 2020; '
                'gene sets with adjusted P-value < 0.001.')
LABEL_NOTE = ('Each pole\'s significant gene sets were given to Claude Sonnet, Claude Haiku and OpenAI Codex with the '
              'GSAI prompt; each model returns a process name and a confidence score (0-1). '
              'Agreement: unanimous = all three models give the same interpretation, majority = two of three.')
LABEL_COLUMNS = {'direction': 'Pole', 'n_terms': 'Significant gene sets', 'consensus_label': 'Consensus label',
                 'agreement': 'Agreement', 'note': 'Note', 'mean_score': 'Mean score',
                 'sonnet_Name': 'Sonnet label', 'sonnet_Score': 'Sonnet score',
                 'haiku_Name': 'Haiku label', 'haiku_Score': 'Haiku score',
                 'codex_Name': 'Codex label', 'codex_Score': 'Codex score'}


def tcga_genesets():
    d = pd.read_csv(HERE / 'TCGA/results/enrichment/significant_genesets.csv')
    d['Top or Bottom'] = d['Top or Bottom'].replace({'bot': 'bottom'})
    return d


def luca_genesets():
    d = pd.read_csv(HERE / 'LuCA/results/luca_significant_genesets.csv')
    assert (d['Component'] == 'MCPC8 (rank 12)').all()
    return d.drop(columns='Component').assign(MCPC=8)[['Gene Set Collection', 'MCPC'] + list(d.columns[2:])]


def labels(path, mcpc_col):
    d = pd.read_csv(HERE / path).drop(columns='id').rename(columns={mcpc_col: 'MCPC', **LABEL_COLUMNS})
    if d['MCPC'].dtype == object:
        d['MCPC'] = d['MCPC'].str.replace('MCPC', '').astype(int)
    return d.sort_values(['MCPC', 'Pole'], ascending=[True, False]).reset_index(drop=True)


def write_frame(wb, name, title, note, df, widths):
    ws = wb.create_sheet(name)
    ws['A1'] = title
    ws['A1'].font = Font(bold=True)
    ws['A2'] = note
    for j, col in enumerate(df.columns, start=1):
        ws.cell(row=4, column=j, value=col).font = Font(bold=True)
        ws.column_dimensions[get_column_letter(j)].width = widths.get(col, 14)
    for i, row in enumerate(df.itertuples(index=False), start=5):
        for j, v in enumerate(row, start=1):
            ws.cell(row=i, column=j, value=None if pd.isna(v) else v)
    ws.freeze_panes = 'A5'


def copy_sheet(wb, name, src, new_label):
    ws = wb.create_sheet(name)
    for row in src.iter_rows():
        for c in row:
            n = ws.cell(row=c.row, column=c.column, value=c.value)
            if c.has_style:
                n.font, n.alignment, n.number_format = copy(c.font), copy(c.alignment), c.number_format
    for k, dim in src.column_dimensions.items():
        ws.column_dimensions[k].width = dim.width
    title = str(ws['A1'].value)
    assert re.match(r'Table S\d+\. ', title), title
    ws['A1'] = re.sub(r'^Table S\d+\.', new_label, title)


wb = openpyxl.Workbook()
wb.remove(wb.active)
gene_widths = {'Gene Set Collection': 26, 'MCPC': 16, 'Top or Bottom': 13, 'Term': 60, 'Genes': 80}
label_widths = {'Consensus label': 45, 'Note': 50, 'Sonnet label': 45, 'Haiku label': 45, 'Codex label': 45}
write_frame(wb, 'Table S2', 'Table S2. Significant gene sets of the TCGA MCPCs (rank 32, MCPC1-MCPC32)',
            ENRICHR_NOTE, tcga_genesets(), gene_widths)
write_frame(wb, 'Table S3', 'Table S3. LLM labels of the TCGA MCPC poles', LABEL_NOTE,
            labels('TCGA/interpret_mcpc/consensus/tcga_mcpc32_consensus_labels.csv', 'MCPC'), label_widths)
write_frame(wb, 'Table S4', 'Table S4. Significant gene sets of MCPC8 (rank 12) in LuCA lung adenocarcinoma cancer cells',
            ENRICHR_NOTE, luca_genesets(), gene_widths)
write_frame(wb, 'Table S5', 'Table S5. LLM labels of the poles of LuCA MCPC8 (rank 12)', LABEL_NOTE,
            labels('LuCA/interpret_mcpc/consensus/luca_mcpc8_consensus_labels.csv', 'component'), label_widths)
bert = openpyxl.load_workbook(HERE / 'BERT/outputs/BERT_supplement_tables.xlsx')
copy_sheet(wb, 'Table S6', bert.worksheets[0], 'Table S6.')
copy_sheet(wb, 'Table S7', bert.worksheets[1], 'Table S7.')
for ws in wb.worksheets:
    ws['A2'].alignment = Alignment(wrap_text=False)
wb.save(OUT)
print('wrote', OUT)
