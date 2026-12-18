"""Shared test data: contexts drawn from the MCPCA model with known A and B.

Run from the repository root: pytest tests
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

P, K, R = 20, 6, 3          # features, contexts, rank
N = 3000                    # samples per context
NOISE = 0.05                # isotropic noise variance


def model_covariances(A, B, noise=0.0):
    """Population covariances A diag(B_i) A^T + noise I, stacked p x p x k."""
    T = np.einsum("pr,kr,qr->pqk", A, B, A)
    return T + noise * np.eye(A.shape[0])[:, :, None]


@pytest.fixture
def truth():
    """Known factors: A (P x R, unit-norm, not orthogonal) and B (K x R, positive)."""
    rng = np.random.default_rng(0)
    A = rng.standard_normal((P, R))
    A /= np.linalg.norm(A, axis=0)
    B = rng.uniform(0.5, 3.0, size=(K, R))
    return A, B


@pytest.fixture
def samples(truth):
    """N samples per context from N(mean_i, A diag(B_i) A^T + NOISE I), with distinct means."""
    A, B = truth
    rng = np.random.default_rng(1)
    return [rng.multivariate_normal(rng.standard_normal(P), A @ np.diag(B[i]) @ A.T + NOISE * np.eye(P),
                                    size=N)
            for i in range(K)]


@pytest.fixture
def high_dim(truth):
    """The same model embedded in 200 features (so a PCA to P components keeps the signal)."""
    A, B = truth
    rng = np.random.default_rng(2)
    basis = np.linalg.qr(rng.standard_normal((200, P)))[0]          # 200 x P, orthonormal columns
    X_list = [rng.multivariate_normal(np.zeros(P), A @ np.diag(B[i]) @ A.T + NOISE * np.eye(P), size=N)
              @ basis.T + 0.5 * rng.standard_normal(200)
              for i in range(K)]
    return X_list, basis @ A, B
