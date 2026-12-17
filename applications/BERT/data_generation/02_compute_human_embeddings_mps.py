#!/usr/bin/env python3
"""Step 3. BERT embeddings of "human".

For every sentence in `human_sentences.csv` that belongs to a book in `ds_metadata.pkl`
and is shorter than 600 characters, computes the `bert-base-uncased` embedding of the
word "human" (mean over its word-piece tokens, last hidden layer). Uses Apple MPS when
available, otherwise CPU. Writes `human_embeddings.npy` and
`human_sentences_with_embeddings.parquet` (row i of each file is the same sentence)."""
import sys
import time
import numpy as np
import pandas as pd
import torch
from pathlib import Path
sys.path.insert(0, '.')
from compute_human_embeddings import find_human_token_positions
from transformers import AutoTokenizer, AutoModel

INPUT_FILE = "human_sentences.csv"
OUTPUT_EMBEDDINGS = "human_embeddings.npy"
OUTPUT_DF = "human_sentences_with_embeddings.parquet"
MODEL_NAME = 'bert-base-uncased'
POOLING = 'mean'


def main():
    print(f"Loading {INPUT_FILE}...")
    df = pd.read_csv(INPUT_FILE)

    ds_metadata = pd.read_pickle('ds_metadata.pkl')
    df = df[(df['dataset_index'].isin(ds_metadata['ds_index'])) & (df['sentence'].str.len() < 600)]
    df = df.reset_index(drop=True)
    print(f"Loaded {len(df)} sentences")

    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")

    print(f"Loading model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device)
    model.eval()

    embeddings = []
    failed_indices = []
    start_time = time.time()

    print(f"\nComputing embeddings for {len(df)} sentences...")
    for idx, row in df.iterrows():
        if (idx + 1) % 500 == 0 or idx == 0:
            elapsed = time.time() - start_time
            avg_time = elapsed / (idx + 1)
            remaining = len(df) - idx - 1
            eta_seconds = avg_time * remaining
            eta_minutes = int(eta_seconds / 60)
            eta_secs = int(eta_seconds % 60)
            progress_pct = ((idx + 1) / len(df)) * 100
            print(f"[{idx+1}/{len(df)}] {progress_pct:.1f}% | ETA: {eta_minutes}m {eta_secs:02d}s", flush=True)

        sentence = row['sentence']
        try:
            positions = find_human_token_positions(sentence, tokenizer)
            if not positions:
                failed_indices.append(idx)
                embeddings.append(None)
                continue

            inputs = tokenizer(sentence, return_tensors='pt', truncation=True, max_length=512)
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model(**inputs)
                hidden_states = outputs.last_hidden_state[0]

            token_start, token_end = positions[0]
            human_tokens = hidden_states[token_start:token_end + 1]

            if POOLING == 'mean':
                embedding = human_tokens.mean(dim=0)
            elif POOLING == 'first':
                embedding = human_tokens[0]
            elif POOLING == 'last':
                embedding = human_tokens[-1]

            embeddings.append(embedding.cpu().numpy())
        except Exception as e:
            print(f"\nError processing sentence {idx}: {e}")
            failed_indices.append(idx)
            embeddings.append(None)

    print(f"\n\nEmbedding computation complete!")
    print(f"Successfully processed: {len(df) - len(failed_indices)}")
    print(f"Failed: {len(failed_indices)}")

    if failed_indices:
        print(f"\nRemoving {len(failed_indices)} failed sentences...")
        df = df.drop(failed_indices).reset_index(drop=True)
        embeddings = [emb for i, emb in enumerate(embeddings) if i not in failed_indices]

    embeddings_array = np.array(embeddings)
    print(f"\nEmbeddings shape: {embeddings_array.shape}")

    print(f"Saving embeddings to {OUTPUT_EMBEDDINGS}...")
    np.save(OUTPUT_EMBEDDINGS, embeddings_array)

    print(f"Saving dataframe to {OUTPUT_DF}...")
    df['embedding_index'] = range(len(df))
    df.to_parquet(OUTPUT_DF, index=False)

    print("\nDone!")


if __name__ == "__main__":
    main()
