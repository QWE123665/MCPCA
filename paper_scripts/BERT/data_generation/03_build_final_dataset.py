#!/usr/bin/env python3
"""Step 4. Final analysis dataset.

Joins each embedded sentence to its book's title, author, publication year and form
(from `ds_metadata.pkl`) and assigns the 20-year period used in the analysis.

Periods are 20 years wide and closed on the right: a book belongs to
(start, start + 20], so a book published in 1820 is in 1800-1820 and one published
in 1800 is out of range. The analysis covers 1800 < year <= 1920 (periods 1800-1820
through 1900-1920).

Writes, in this folder (row i of each file is the same sentence):
  human_sentences_final.parquet  (sentence, dataset_index, title, author, year,
                                   class, period, context)
  human_embeddings_final.npy
"""
import numpy as np
import pandas as pd

new_df = pd.read_parquet('human_sentences_with_embeddings.parquet')
new_emb = np.load('human_embeddings.npy')
ds_metadata = pd.read_pickle('ds_metadata.pkl').rename(columns={1: 'title', 2: 'year', 3: 'url'})

merged = new_df.merge(ds_metadata[['ds_index', 'title', 'year', 'class']],
                       left_on='dataset_index', right_on='ds_index', how='inner')
merged = merged[(merged['year'] > 1800) & (merged['year'] <= 1920)].reset_index(drop=False).rename(
    columns={'index': '_orig_row'})

period_start = (np.ceil(merged['year'] / 20) * 20 - 20).astype(int)
merged['period'] = period_start.astype(str) + '-' + (period_start + 20).astype(str)
merged['context'] = merged['class'] + '--' + merged['period']

# Gutenberg's short title is "<Title> by <Author>": split it into title and author.
split = merged['title'].str.split(' by ', n=1, expand=True)
merged['author'] = split[1].fillna('')
merged['title'] = split[0]

final_embeddings = new_emb[merged['_orig_row'].values]
final_labels = merged[['sentence', 'dataset_index', 'title', 'author', 'year', 'class', 'period', 'context']].reset_index(drop=True)

print(f"final rows: {len(final_labels)}")
print(final_labels['context'].value_counts().sort_index())

final_labels.to_parquet('human_sentences_final.parquet', index=False)
np.save('human_embeddings_final.npy', final_embeddings)
print("\nSaved human_sentences_final.parquet and human_embeddings_final.npy")
