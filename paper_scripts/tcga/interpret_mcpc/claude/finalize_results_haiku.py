#!/usr/bin/env python3
"""Parse the Claude Haiku answers in responses_haiku.json with GSAI's unmodified process_analysis
and assemble the Haiku label table, joined to ../gsai_input_terms.csv.
"""
import json
import re
import sys

sys.path.insert(0, '../gsai_src')
from utils.llm_analysis_utils import process_analysis

import numpy as np
import pandas as pd

responses = json.load(open('responses_haiku.json'))
terms_df = pd.read_csv('../gsai_input_terms.csv').set_index('id')

rows = []
for rid, analysis in responses.items():
    llm_name, llm_score, llm_analysis = process_analysis(analysis)
    try:
        llm_score_value = float(re.sub("[^0-9.-]", "", llm_score))
    except ValueError:
        llm_score_value = llm_score
    rows.append(dict(
        id=rid,
        MCPC=terms_df.loc[rid, 'MCPC'],
        direction=terms_df.loc[rid, 'direction'],
        n_terms=terms_df.loc[rid, 'n_terms'],
        claude_haiku_Name=llm_name,
        claude_haiku_Score=llm_score_value,
        claude_haiku_Analysis=llm_analysis,
    ))

out = pd.DataFrame(rows)
bins = [-np.inf, 0, 0.81, 0.86, np.inf]
labels = ['Name not assigned', 'Low Confidence', 'Medium Confidence', 'High Confidence']
out['claude_haiku_Score bins'] = pd.cut(out['claude_haiku_Score'], bins=bins, labels=labels)

assert len(out) == len(terms_df), (len(out), len(terms_df))
assert out['claude_haiku_Name'].astype(str).str.strip().ne('').all()

out.to_csv('mcpc_rank32_haiku_llm_labels.csv', index=False)
print(out[['id', 'claude_haiku_Name', 'claude_haiku_Score', 'claude_haiku_Score bins']].to_string(index=False))
print(f"\nwrote mcpc_rank32_haiku_llm_labels.csv ({len(out)} rows)")
