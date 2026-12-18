"""fit_tensor, fit_covariance and cov_tensor."""
import numpy as np
import pytest

import mcpca
from conftest import K, P, R, model_covariances


def matched_B(A, A_hat, B_hat):
    """B_hat's columns reordered to match A's columns."""
    _, _, matched = mcpca.similarity_measures(A, A_hat)
    return B_hat[:, matched]


def test_cov_tensor(samples):
    T = mcpca.cov_tensor(samples)
    assert T.shape == (P, P, K)
    for i, X in enumerate(samples):
        np.testing.assert_allclose(T[:, :, i], np.cov(X, rowvar=False))


def test_fit_tensor_recovers_exact_model(truth):
    A, B = truth
    T = model_covariances(A, B)
    A_hat, B_hat = mcpca.fit_tensor(T, R, verbose=False, random_state=0)
    assert A_hat.shape == (P, R) and B_hat.shape == (K, R)
    np.testing.assert_allclose(np.linalg.norm(A_hat, axis=0), 1.0)
    assert mcpca.similarity_measures(A, A_hat)[0] > 0.9999
    np.testing.assert_allclose(matched_B(A, A_hat, B_hat), B, rtol=1e-4)


def test_fit_tensor_from_finite_samples(truth, samples):
    A, B = truth
    A_hat, B_hat = mcpca.fit_tensor(mcpca.cov_tensor(samples), R, verbose=False, random_state=0)
    assert mcpca.similarity_measures(A, A_hat)[0] > 0.98
    np.testing.assert_allclose(matched_B(A, A_hat, B_hat), B, rtol=0.15)


def test_loadings_are_nonnegative_even_without_structure():
    rng = np.random.default_rng(3)
    X_list = [rng.standard_normal((200, P)) for _ in range(K)]
    _, B_hat = mcpca.fit_tensor(mcpca.cov_tensor(X_list), R, verbose=False, random_state=0)
    assert (B_hat >= 0).all()


def test_fit_covariance_equals_fit_tensor(samples):
    covs = [np.cov(X, rowvar=False) for X in samples]
    A1, B1 = mcpca.fit_covariance(covs, R, verbose=False, random_state=0)
    A2, B2 = mcpca.fit_tensor(np.stack(covs, axis=2), R, verbose=False, random_state=0)
    np.testing.assert_array_equal(A1, A2)
    np.testing.assert_array_equal(B1, B2)


def test_fit_covariance_rejects_bad_input(samples):
    C = np.cov(samples[0], rowvar=False)
    with pytest.raises(ValueError):
        mcpca.fit_covariance([C, C[:-1, :-1]], R, verbose=False)      # shapes differ
    with pytest.raises(ValueError):
        mcpca.fit_covariance([np.triu(C)], R, verbose=False)          # not symmetric
    with pytest.raises(ValueError):
        mcpca.fit_covariance([], R, verbose=False)


def test_random_state_is_reproducible_and_leaves_numpy_alone(samples):
    T = mcpca.cov_tensor(samples)
    np.random.seed(123)
    before = np.random.get_state()[1].copy()
    A1, _ = mcpca.fit_tensor(T, R, verbose=False, random_state=7)
    A2, _ = mcpca.fit_tensor(T, R, verbose=False, random_state=7)
    np.testing.assert_array_equal(A1, A2)
    np.testing.assert_array_equal(np.random.get_state()[1], before)


def test_global_seed_reproduces_when_no_random_state(samples):
    T = mcpca.cov_tensor(samples)
    np.random.seed(5)
    A1, _ = mcpca.fit_tensor(T, R, verbose=False)
    np.random.seed(5)
    A2, _ = mcpca.fit_tensor(T, R, verbose=False)
    np.testing.assert_array_equal(A1, A2)


def test_verbose_prints_progress(truth, capsys):
    mcpca.fit_tensor(model_covariances(*truth), R, random_state=0)
    assert "fit_tensor" in capsys.readouterr().out
