"""Build one GSAI prompt per MCPC pole: gsai_input_terms.csv -> prompts.json.

Each prompt is GSAI's make_user_prompt_with_score (unmodified, from
../../tcga/interpret_mcpc/gsai_src) applied to the pole's list of significant
gene-set terms. The same prompts.json is given to every model (Claude Sonnet,
Claude Haiku, Codex).
"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'tcga/interpret_mcpc/gsai_src'))
from utils.prompt_factory import make_user_prompt_with_score  # noqa: E402

df = pd.read_csv(HERE / 'gsai_input_terms.csv')
prompts = {row.id: make_user_prompt_with_score(row.Terms.split(' | ')) for row in df.itertuples()}
with open(HERE / 'prompts.json', 'w') as f:
    json.dump(prompts, f, indent=1)
print('built', len(prompts), 'prompts ->', HERE / 'prompts.json')
