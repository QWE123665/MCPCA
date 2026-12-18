"""The MCPCA class: fit on samples, covariances or a tensor; transform; parameters."""
import numpy as np
import pytest

import mcpca
from conftest import K, N, P, R


def fitted(X, **kwargs):
    return mcpca.MCPCA(n_components=R, random_state=0, verbose=False, **kwargs).fit(X)


def test_fit_on_samples(truth, samples):
    A, _ = truth
    model = fitted(samples)
    assert model.components_.shape == (P, R)
    assert model.loadings_.shape == (K, R)
    assert (model.loadings_ >= 0).all()
    assert mcpca.similarity_measures(A, model.components_)[0] > 0.98
    assert len(model.means_) == K
    np.testing.assert_allclose(model.means_[0].ravel(), samples[0].mean(axis=0))
    assert (model.n_components_, model.n_features_in_, model.n_contexts_in_) == (R, P, K)


def test_input_types_give_the_same_fit(samples):
    covs = [np.cov(X, rowvar=False) for X in samples]
    by_data = fitted(samples)
    for model in (fitted(covs, input="covariance"), fitted(np.stack(covs, axis=2), input="tensor")):
        np.testing.assert_allclose(model.components_, by_data.components_, atol=1e-10)
        np.testing.assert_allclose(model.loadings_, by_data.loadings_, atol=1e-10)
        assert model.means_ is None


def test_input_errors(samples):
    with pytest.raises(ValueError):
        fitted(samples, input="samples")
    with pytest.raises(ValueError):
        fitted(np.zeros((P, P - 1, K)), input="tensor")
    with pytest.raises(ValueError):
        mcpca.MCPCA(n_components=R, verbose=False).fit([samples[0], samples[1][:, :-1]])
    with pytest.raises(TypeError):
        mcpca.MCPCA()                                       # the rank is required


def test_joint_scores_are_least_squares(samples):
    model = fitted(samples)
    A = model.components_
    Z_list = model.transform(samples)
    assert [Z.shape for Z in Z_list] == [(N, R)] * K
    for X, mean, Z in zip(samples, model.means_, Z_list):
        residual = (X - mean) - Z @ A.T
        np.testing.assert_allclose(residual @ A, 0, atol=1e-8)     # normal equations


def test_single_scores_are_projections(samples):
    model = fitted(samples)
    Z_list = model.transform(samples, scores="single")
    for X, mean, Z in zip(samples, model.means_, Z_list):
        np.testing.assert_allclose(Z, (X - mean) @ model.components_)
    with pytest.raises(ValueError):
        model.transform(samples, scores="both")


def test_joint_and_single_agree_for_orthogonal_components(samples):
    model = fitted(samples)
    model.components_ = np.linalg.qr(model.components_)[0]
    np.testing.assert_allclose(np.vstack(model.transform(samples)),
                               np.vstack(model.transform(samples, scores="single")), atol=1e-10)


def test_transform_concatenated_and_fit_transform(samples):
    model = fitted(samples)
    Z, ctx = model.transform(samples, return_list=False)
    np.testing.assert_allclose(Z, np.vstack(model.transform(samples)))
    np.testing.assert_array_equal(np.bincount(ctx), [N] * K)
    Z_once = mcpca.MCPCA(n_components=R, random_state=0, verbose=False).fit_transform(samples)
    np.testing.assert_allclose(np.vstack(Z_once), np.vstack(model.transform(samples)))
    with pytest.raises(ValueError):
        mcpca.MCPCA(n_components=R, input="tensor", verbose=False).fit_transform(samples)


def test_store_tensor_and_verbose(samples, capsys):
    model = mcpca.MCPCA(n_components=R, random_state=0).fit(samples, store_tensor=True)
    np.testing.assert_allclose(model.tensor_, mcpca.cov_tensor(samples))
    assert "fit_tensor" in capsys.readouterr().out            # verbose by default
    fitted(samples)
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""


def test_params_round_trip():
    model = mcpca.MCPCA(n_components=R)
    model.set_params(**{**model.get_params(), "random_state": 4})
    assert model.get_params() == {"n_components": R, "input": "data", "pca": None,
                                  "random_state": 4, "verbose": True}
