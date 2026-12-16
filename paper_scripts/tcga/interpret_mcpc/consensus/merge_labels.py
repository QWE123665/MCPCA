from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

sonnet = pd.read_csv(ROOT / 'claude/mcpc_rank32_claude_llm_labels.csv')
haiku = pd.read_csv(ROOT / 'claude/mcpc_rank32_haiku_llm_labels.csv')
codex = pd.read_csv(ROOT / 'codex/mcpc_rank32_codex_llm_labels.csv')

sonnet = sonnet.rename(columns={
    'claude_sonnet_Name': 'sonnet_Name', 'claude_sonnet_Score': 'sonnet_Score',
    'claude_sonnet_Analysis': 'sonnet_Analysis',
})[['id', 'MCPC', 'direction', 'n_terms', 'sonnet_Name', 'sonnet_Score', 'sonnet_Analysis']]

haiku = haiku.rename(columns={
    'claude_haiku_Name': 'haiku_Name', 'claude_haiku_Score': 'haiku_Score',
    'claude_haiku_Analysis': 'haiku_Analysis',
})[['id', 'haiku_Name', 'haiku_Score', 'haiku_Analysis']]

codex = codex.rename(columns={
    'codex_Name': 'codex_Name', 'codex_Score': 'codex_Score', 'codex_Analysis': 'codex_Analysis',
})[['id', 'codex_Name', 'codex_Score', 'codex_Analysis']]

merged = sonnet.merge(haiku, on='id', validate='one_to_one').merge(codex, on='id', validate='one_to_one')
assert len(merged) == len(sonnet)
merged.to_csv(HERE / 'merged_three_model_labels.csv', index=False)
print(merged[['id', 'sonnet_Name', 'sonnet_Score', 'haiku_Name', 'haiku_Score', 'codex_Name', 'codex_Score']].to_string())
