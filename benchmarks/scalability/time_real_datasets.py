"""
Times the decomposition of each real dataset in applications/, with the
tensor, rank and seed its analysis uses, as the two steps the synthetic
sweeps time (timing.decompose_timed: spm_21sym, then NNLS for B).

    dataset       tensor                                                    rank  seed
    MNIST         cov_tensor of background, foreground_0_2, foreground_1_2   18     0
    Human-monkey  Human_monkey/data/stacked_cov_1000_pc.npy                  24     0
    TCGA          TCGA/data/T.npy                                            32     0
    LuCA          LuCA/data/T_luca.npy                                       12     0
    BERT          per-context np.cov of the BERT embeddings                  10    18
    Perturb-seq   Perturb-seq/data/T_base.npy                                15     0

Each dataset's files must be in place under applications/ (see that
experiment's README). Perturb-seq's tensor is 1000 x 1000 x 1853 and needs
~64 GB of memory; run on the cluster with submit_real_datasets.sbatch.

Writes results/real_dataset_timings.json (one record per dataset, merged
with the records already there, so datasets can be timed separately).

    python time_real_datasets.py                       # all six
    python time_real_datasets.py --datasets mnist tcga
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from timing import decompose_timed

HERE = Path(__file__).resolve().parent
APPS = HERE.parents[1] / "applications"
OUT_PATH = HERE / "results" / "real_dataset_timings.json"


def load_mnist():
    import mcpca
    d = APPS / "MNIST" / "data"
    X = [np.load(d / f"{c}.npy").reshape(-1, 784) for c in ("background", "foreground_0_2", "foreground_1_2")]
    return mcpca.cov_tensor(X)


def load_bert():
    import pandas as pd
    d = APPS / "BERT" / "data_generation"
    labels = pd.read_parquet(d / "human_sentences_final.parquet")
    embeddings = np.load(d / "human_embeddings_final.npy")
    covs = [np.cov(embeddings[labels.index[labels["context"] == ctx]].T)
            for ctx in sorted(labels["context"].unique())]
    return np.stack(covs, axis=2)


# name: (label, tensor loader, rank, seed)
DATASETS = {
    "mnist":      ("MNIST", load_mnist, 18, 0),
    "hm":         ("Human–monkey", lambda: np.load(APPS / "Human_monkey" / "data" / "stacked_cov_1000_pc.npy"), 24, 0),
    "tcga":       ("TCGA", lambda: np.load(APPS / "TCGA" / "data" / "T.npy"), 32, 0),
    "luca":       ("LuCA", lambda: np.load(APPS / "LuCA" / "data" / "T_luca.npy"), 12, 0),
    "bert":       ("BERT", load_bert, 10, 18),
    "perturbseq": ("Perturb-seq", lambda: np.load(APPS / "Perturb-seq" / "data" / "T_base.npy"), 15, 0),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--out", default=str(OUT_PATH))
    args = ap.parse_args()

    records = {}
    if os.path.exists(args.out):
        with open(args.out) as f:
            records = {rec["name"]: rec for rec in json.load(f)}

    for name in args.datasets:
        label, load, rank, seed = DATASETS[name]
        T = load()
        p, _, k = T.shape
        np.random.seed(seed)
        _, _, t_svd, t_nnls = decompose_timed(T, rank)
        records[name] = dict(name=name, label=label, p=p, k=k, r=rank, seed=seed, t_svd=t_svd, t_nnls=t_nnls)
        print(f"{label}: p={p} k={k} r={rank}  t_svd={t_svd:.3f}s  t_nnls={t_nnls:.3f}s", flush=True)
        del T

        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump([records[n] for n in DATASETS if n in records], f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
