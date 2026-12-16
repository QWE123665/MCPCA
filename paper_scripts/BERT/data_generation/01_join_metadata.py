#!/usr/bin/env python3
"""Step 2. Book-level metadata.

Joins the Project Gutenberg subject headings (HuggingFace `sedthh/gutenberg_english`)
with publication years from `metadata.csv`, and labels each book Fiction ("novel") or
Science/Philosophy by keyword on its subjects. Writes `ds_metadata.pkl` in this folder."""
import ast
import pandas as pd
from tqdm import tqdm
from datasets import load_dataset


def classify_book(subjects):
    if not subjects:
        return None
    subjects_lower = subjects.lower()
    sci_phil_keywords = [
        'science', 'philosophy', 'physics', 'chemistry', 'biology',
        'mathematics', 'astronomy', 'psychology', 'logic', 'ethics',
        'metaphysics', 'epistemology', 'natural history', 'geology',
        'evolution', 'scientific', 'mathematics', 'algebra', 'geometry',
        'medicine', 'anatomy', 'botany', 'zoology', 'technology',
        'engineering', 'political science', 'economics', 'sociology'
    ]
    novel_keywords = [
        'fiction', 'novel', 'romance', 'adventure', 'mystery',
        'detective', 'gothic', 'love stories', 'short stories',
        'fantasy', 'science fiction', 'historical fiction', 'thriller',
        'western', 'sea stories', 'war stories', 'humorous stories'
    ]
    has_sci_phil = any(kw in subjects_lower for kw in sci_phil_keywords)
    has_novel = any(kw in subjects_lower for kw in novel_keywords)
    if has_sci_phil and not has_novel:
        return 'science_philosophy'
    elif has_novel and not has_sci_phil:
        return 'novel'
    elif has_novel:
        return 'novel'
    return None


def main():
    print("loading gutenberg dataset (cached)...")
    ds = load_dataset("sedthh/gutenberg_english")

    print("computing per-book subjects/text_ids...")
    subjects = {}
    subjects_raw = {}
    text_ids = {}
    for i in tqdm(range(len(ds['train']))):
        meta = ast.literal_eval(ds['train'][i]['METADATA'])
        subjects[i] = classify_book(meta['subjects'])
        subjects_raw[i] = meta['subjects']
        text_ids[i] = meta['text_id']

    print("loading metadata.csv...")
    deepmind_ds = pd.read_csv('metadata.csv', header=None, index_col=0)

    comb = pd.concat(
        [pd.Series(text_ids).reset_index().set_index(0), deepmind_ds],
        axis=1,
    ).dropna()

    class_df = pd.DataFrame({'class': subjects, 'subjects_raw': subjects_raw}).dropna(subset=['class'])
    print(class_df['class'].value_counts())

    ds_metadata = pd.merge(comb, class_df, left_on='index', right_index=True).rename(
        {'index': 'ds_index'}, axis=1
    )
    ds_metadata.to_pickle('ds_metadata.pkl')
    print(f"Saved ds_metadata.pkl: {len(ds_metadata)} rows")
    print(ds_metadata.head())


if __name__ == "__main__":
    main()
