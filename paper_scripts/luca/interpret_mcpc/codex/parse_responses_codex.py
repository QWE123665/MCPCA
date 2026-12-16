#!/usr/bin/env python3
"""Validate the Codex answers to ../prompts.json (responses_codex.json) and parse them with
GSAI's unmodified process_analysis into luca_mcpc8_codex_labels.csv.

Stricter than ../claude/parse_responses.py: it checks the two pole ids, the term counts,
the `Process: <name> (<score>)` header and blank line, the score range, and that the saved
table reads back identically.
"""
from pathlib import Path
import inspect
import json
import math
import re
import sys
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
GSAI_SRC = HERE.parents[2] / 'tcga/interpret_mcpc/gsai_src'
sys.path.insert(0, str(GSAI_SRC))
from utils.llm_analysis_utils import process_analysis
import pandas as pd

EXPECTED = {'mcpc8_top': 139, 'mcpc8_bottom': 112}
HEADER = re.compile(r'Process: (?P<name>\S(?:[^\n]*\S)?) \((?P<score>0\.\d{2}|1\.00)\)')
FALLBACK = 'System of unrelated proteins'
BIN_LABELS = ['Name not assigned', 'Low Confidence', 'Medium Confidence', 'High Confidence']
BINS = [float('-inf'), 0, 0.81, 0.86, float('inf')]


def validate_response(identifier, response):
    if not isinstance(response, str):
        raise ValueError(f'{identifier}: response must be a string')
    lines = response.split('\n', 2)
    if len(lines) != 3 or lines[1] != '' or not lines[2].strip():
        raise ValueError(f'{identifier}: expected header, blank line, and nonempty analysis')
    match = HEADER.fullmatch(lines[0])
    if match is None:
        raise ValueError(f'{identifier}: invalid Process header')
    name, score_text, analysis = process_analysis(response)
    score = float(score_text)
    if name != match['name'] or score != float(match['score']):
        raise ValueError(f'{identifier}: parser output disagrees with validated header')
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError(f'{identifier}: score outside [0, 1]')
    if (name == FALLBACK) != (score == 0):
        raise ValueError(f'{identifier}: fallback name and zero score must co-occur')
    if not analysis.strip() or analysis == 'No description for the name':
        raise ValueError(f'{identifier}: parser returned missing analysis')
    return name, score, analysis


def check_validation_guards():
    # Exercise meaningful failure paths, including both directions of the fallback rule.
    invalid = [
        'Process: Example (0.90)\nMissing blank line',
        'Example (0.90)\n\nAnalysis',
        'Process: Example (1.10)\n\nAnalysis',
        'Process: Example (0.90)\n\n',
        'Process: Example (0.00)\n\nAnalysis',
        f'Process: {FALLBACK} (0.50)\n\nAnalysis',
    ]
    for response in invalid:
        try:
            validate_response('validation_guard', response)
        except ValueError:
            continue
        raise AssertionError('An invalid response was accepted')
    validate_response('valid_fallback', f'Process: {FALLBACK} (0.00)\n\nNo coherent process.')
    boundary_scores = pd.Series([0, 0.81, 0.86, 0.87, 1])
    actual = pd.cut(boundary_scores, BINS, labels=BIN_LABELS).astype(str).tolist()
    assert actual == ['Name not assigned', 'Low Confidence', 'Medium Confidence',
                      'High Confidence', 'High Confidence']


def main():
    parser_path = Path(inspect.getfile(process_analysis)).resolve()
    expected_parser = (GSAI_SRC / 'utils/llm_analysis_utils.py').resolve()
    if parser_path != expected_parser:
        raise RuntimeError(f'Unexpected parser module: {parser_path}')
    check_validation_guards()
    responses_path = HERE / 'responses_codex.json'
    responses = json.loads(responses_path.read_text(encoding='utf-8'))
    if len(responses) != 2 or set(responses) != set(EXPECTED):
        raise ValueError('Expected exactly the two requested response IDs')
    source = HERE.parent / 'gsai_input_terms.csv'
    terms_df = pd.read_csv(source)
    required = ['id', 'component', 'direction', 'n_terms', 'Terms']
    if not set(required).issubset(terms_df.columns):
        raise ValueError('Input CSV lacks required columns')
    if len(terms_df) != 2 or terms_df['id'].duplicated().any() or set(terms_df['id']) != set(EXPECTED):
        raise ValueError('Input term IDs do not match the two requested IDs')
    for row in terms_df.itertuples(index=False):
        if len(row.Terms.split(' | ')) != int(row.n_terms) or int(row.n_terms) != EXPECTED[row.id]:
            raise ValueError(f'{row.id}: incorrect term count')
        if str(row.component) != 'MCPC8' or row.direction not in ['top', 'bottom'] or row.id != f'{row.component.lower()}_{row.direction}':
            raise ValueError(f'{row.id}: inconsistent component/direction')
    parsed = []
    for identifier, response in responses.items():
        name, score, analysis = validate_response(identifier, response)
        parsed.append({'id': identifier, 'codex_Name': name,
                       'codex_Score': score, 'codex_Analysis': analysis})
    result = terms_df[['id', 'component', 'direction', 'n_terms']].merge(
        pd.DataFrame(parsed), on='id', how='left', validate='one_to_one', sort=False)
    result['codex_Score bins'] = pd.cut(result['codex_Score'], bins=BINS, labels=BIN_LABELS)
    columns = ['id', 'component', 'direction', 'n_terms', 'codex_Name', 'codex_Score',
               'codex_Analysis', 'codex_Score bins']
    result = result[columns]
    if result.isna().any().any() or len(result) != 2:
        raise ValueError('Missing data after parsing and join')
    output = HERE / 'luca_mcpc8_codex_labels.csv'
    result.to_csv(output, index=False)
    reread = pd.read_csv(output)
    if reread.columns.tolist() != columns or len(reread) != 2 or set(reread['id']) != set(EXPECTED):
        raise ValueError('Saved CSV failed round-trip validation')
    for row in reread.itertuples(index=False):
        name, score, analysis = validate_response(row.id, responses[row.id])
        if row.codex_Name != name or row.codex_Score != score or row.codex_Analysis != analysis:
            raise ValueError(f'{row.id}: saved CSV differs from parsed response')
    print(result[['id', 'n_terms', 'codex_Name', 'codex_Score', 'codex_Score bins']].to_string(index=False))
    print('\nValidated output:', output)


if __name__ == '__main__':
    main()
