"""Parse the Claude answers to prompts.json into a label table.

    python parse_responses.py sonnet   # responses_sonnet.json -> tcga_mcpc32_claude_sonnet_labels.csv
    python parse_responses.py haiku    # responses_haiku.json  -> tcga_mcpc32_claude_haiku_labels.csv

Each answer is parsed with GSAI's unmodified process_analysis into a process name,
a confidence score and the analysis text, and the score is binned with GSAI's
confidence cut-offs.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'gsai_src'))
from utils.llm_analysis_utils import process_analysis  # noqa: E402

RESPONSES = {'sonnet': 'responses_sonnet.json', 'haiku': 'responses_haiku.json'}
model = sys.argv[1] if len(sys.argv) > 1 else 'sonnet'
col = f'claude_{model}'

responses = json.load(open(HERE / RESPONSES[model]))
terms_df = pd.read_csv(HERE.parent / 'gsai_input_terms.csv').set_index('id')
assert set(responses) == set(terms_df.index), 'answers and poles differ'
rows = []
for rid, analysis in responses.items():
    llm_name, llm_score, llm_analysis = process_analysis(analysis)
    try:
        llm_score_value = float(re.sub("[^0-9.-]", "", llm_score))
    except ValueError:
        llm_score_value = llm_score
    rows.append({
        'id': rid, 'MCPC': terms_df.loc[rid, 'MCPC'], 'direction': terms_df.loc[rid, 'direction'],
        'n_terms': terms_df.loc[rid, 'n_terms'], f'{col}_Name': llm_name,
        f'{col}_Score': llm_score_value, f'{col}_Analysis': llm_analysis,
    })
out = pd.DataFrame(rows)
bins = [-np.inf, 0, 0.81, 0.86, np.inf]
labels = ['Name not assigned', 'Low Confidence', 'Medium Confidence', 'High Confidence']
out[f'{col}_Score bins'] = pd.cut(out[f'{col}_Score'], bins=bins, labels=labels)
out.to_csv(HERE / f'tcga_mcpc32_{col}_labels.csv', index=False)
print(out[['id', f'{col}_Name', f'{col}_Score', f'{col}_Score bins']].to_string(index=False))
