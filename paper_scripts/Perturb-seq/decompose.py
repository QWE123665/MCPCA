"""MCPCA decomposition of the Perturb-seq covariance tensor at one rank.

Input   data/T_base.npy, data/context_labels.json   (make_data.py)
Output  results/A_r{rank}.npy     1000 x rank shared components
        results/B_r{rank}.pkl     1853 x rank non-negative context loadings (DataFrame indexed by knockdown)

The paper uses ranks 5, 10, ..., 50 (decompose.sbatch runs one rank per array task).
T_base.npy is 7.4 GB; one rank needs about 64 GB of memory.

usage: python decompose.py --rank 15
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import mcpca

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rank", type=int, required=True)
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()

    T_base = np.load(DATA / "T_base.npy")
    with open(DATA / "context_labels.json") as f:
        context_labels = json.load(f)

    np.random.seed(0)
    A, B = mcpca.MCPCA_decompose(T_base, args.rank)

    np.save(RESULTS / f"A_r{args.rank}.npy", A)
    pd.DataFrame(B, index=context_labels).to_pickle(RESULTS / f"B_r{args.rank}.pkl")
    print(f"rank {args.rank}: A {A.shape}, B {B.shape}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
