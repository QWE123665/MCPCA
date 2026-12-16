#!/usr/bin/env python3
"""Validate the Codex answers to ../prompts.json (responses_codex.json) and parse them with
GSAI's unmodified process_analysis into tcga_mcpc32_codex_labels.csv.

Stricter than ../claude/parse_responses.py: it checks that the answer ids match the poles, the
`Process: <name> (<score>)` header, the score range, and that the fallback name and a zero score
occur together.
"""
from pathlib import Path
import json
import re
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
GSAI_SRC = HERE.parent / 'gsai_src'
sys.path.insert(0, str(GSAI_SRC))
from utils.llm_analysis_utils import process_analysis
import pandas as pd


def main():
    responses = json.loads((HERE / 'responses_codex.json').read_text(encoding='utf-8'))
    metadata = pd.read_csv(
        HERE.parent / 'gsai_input_terms.csv',
        usecols=['id', 'MCPC', 'direction', 'n_terms'],
    )
    if len(responses) != len(metadata):
        raise ValueError('Expected one response per metadata row')
    if metadata['id'].duplicated().any() or set(metadata['id']) != set(responses):
        raise ValueError('Response and metadata IDs must match one-to-one')

    rows = []
    for identifier, response in responses.items():
        if not isinstance(response, str) or not re.fullmatch(
            r'Process: .+ \((?:0\.\d{2}|1\.00)\)', response.split('\n')[0]
        ):
            raise ValueError(f'Invalid first-line format: {identifier}')
        if not response.partition('\n\n')[2].strip():
            raise ValueError(f'Missing analysis: {identifier}')
        name, score, analysis = process_analysis(response)
        score = float(score)
        if not 0 <= score <= 1 or not analysis.strip() or analysis == 'No description for the name':
            raise ValueError(f'Invalid parsed result: {identifier}')
        if name.startswith('System of unrelated') != (score == 0):
            raise ValueError(f'Fallback name and zero score must agree: {identifier}')
        rows.append({
            'id': identifier,
            'codex_Name': name,
            'codex_Score': score,
            'codex_Analysis': analysis,
        })

    result = metadata.merge(pd.DataFrame(rows), on='id', how='left', validate='one_to_one', sort=False)
    labels = ['Name not assigned', 'Low Confidence', 'Medium Confidence', 'High Confidence']
    result['codex_Score bins'] = pd.cut(
        result['codex_Score'],
        bins=[float('-inf'), 0, 0.81, 0.86, float('inf')],
        labels=labels,
    )
    columns = ['id', 'MCPC', 'direction', 'n_terms', 'codex_Name', 'codex_Score',
               'codex_Analysis', 'codex_Score bins']
    result = result[columns]
    if result.isna().any().any():
        raise ValueError('Unexpected missing joined or parsed values')
    output = HERE / 'tcga_mcpc32_codex_labels.csv'
    result.to_csv(output, index=False)
    reloaded = pd.read_csv(output)
    assert len(reloaded) == len(metadata) and reloaded.columns.tolist() == columns
    counts = result['codex_Score bins'].value_counts(sort=False)
    print(f'Parsed {len(responses)}/{len(metadata)} responses using:', GSAI_SRC / 'utils/llm_analysis_utils.py')
    for label in ['High Confidence', 'Medium Confidence', 'Low Confidence', 'Name not assigned']:
        print(f'{label}: {int(counts[label])}')
    examples = result.set_index('id').head(3)[['codex_Name', 'codex_Score']]
    print('\nExamples:')
    print(examples.to_string())
    print('\nSaved:', output)


if __name__ == '__main__':
    main()
