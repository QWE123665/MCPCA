#!/usr/bin/env python3
"""Build the GSAI prompt for every MCPC pole in ../gsai_input_terms.csv.

Uses GSAI's unmodified make_user_prompt_with_score (../gsai_src/utils/prompt_factory.py), passing
the pole's list of enriched terms where GSAI passes gene symbols. See ../gsai_src/PROVENANCE.md.

Output: prompts.json, {id: prompt_text} for all 58 poles. The same prompts are given to all
three models (Claude Sonnet, Claude Haiku, Codex).
"""
import json
import sys

sys.path.insert(0, '../gsai_src')
from utils.prompt_factory import make_user_prompt_with_score

import pandas as pd

df = pd.read_csv('../gsai_input_terms.csv')

prompts = {}
for _, row in df.iterrows():
    terms = row['Terms'].split(' | ')
    prompts[row['id']] = make_user_prompt_with_score(terms)

with open('prompts.json', 'w') as f:
    json.dump(prompts, f, indent=1)

print(f"wrote prompts.json ({len(prompts)} prompts, built with GSAI's own make_user_prompt_with_score)")
print(f"example prompt length (id={df.iloc[0]['id']}): {len(prompts[df.iloc[0]['id']])} chars")
