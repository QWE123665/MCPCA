"""run_rank_selection and robustness_scores."""
import numpy as np
import pytest

import mcpca
from conftest import K, N, R

RANKS = (1, R + 3)
OPTS = dict(seeds=4, boot=3, gap=1, verbose=False)


@pytest.fixture(scope="module")
def planted_samples():
    """Contexts sharing R directions in 12 features; enough samples for a clear answer."""
    rng = np.random.default_rng(10)
    A = rng.standard_normal((12, R))
    A /= np.linalg.norm(A, axis=0)
    B = rng.uniform(0.5, 3.0, size=(K, R))
    return [rng.multivariate_normal(np.zeros(12), A @ np.diag(B[i]) @ A.T + 0.05 * np.eye(12), size=N)
            for i in range(K)]


@pytest.fixture(scope="module")
def results(planted_samples):
    return mcpca.run_rank_selection(mcpca.cov_tensor(planted_samples), *RANKS,
                                    raw_data=np.vstack(planted_samples),
                                    raw_groups=np.repeat(np.arange(K), N), **OPTS)


def test_result_rows(results):
    assert [row["r"] for row in results] == list(range(RANKS[0], RANKS[1] + 1))
    for row in results:
        assert len(row["init"]) == OPTS["seeds"] * (OPTS["seeds"] - 1) // 2
        assert len(row["persist"]) == OPTS["seeds"]
        assert len(row["boot"]) == OPTS["boot"]


def test_picks_the_true_rank(results):
    scores = mcpca.robustness_scores(results, threshold=0.9)
    assert all(0.0 <= s <= 1.0 for s in scores.values())
    assert scores[R] > 0.99
    assert max(r for r, s in scores.items() if s > 0.99) == R      # every larger rank scores lower


def test_reproducible_and_leaves_numpy_alone(planted_samples, results):
    np.random.seed(11)
    before = np.random.get_state()[1].copy()
    again = mcpca.run_rank_selection(mcpca.cov_tensor(planted_samples), *RANKS,
                                     raw_data=np.vstack(planted_samples),
                                     raw_groups=np.repeat(np.arange(K), N), **OPTS)
    np.testing.assert_array_equal(np.random.get_state()[1], before)
    assert [row["init"] for row in again] == [row["init"] for row in results]


def test_bootstrap_is_optional_and_cache_is_reused(planted_samples, tmp_path):
    T = mcpca.cov_tensor(planted_samples)
    first = mcpca.run_rank_selection(T, 2, 3, seeds=3, gap=1, verbose=False, cache_dir=tmp_path)
    assert all(row["boot"] is None for row in first)
    assert list(tmp_path.glob("*.npy"))
    second = mcpca.run_rank_selection(T, 2, 3, seeds=3, gap=1, verbose=False, cache_dir=tmp_path)
    assert [row["init"] for row in second] == [row["init"] for row in first]
