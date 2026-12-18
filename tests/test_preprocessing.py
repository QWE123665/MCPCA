"""PCA preprocessing: pca_reduce, PCAReduction and MCPCA(..., pca=...)."""
import numpy as np
import pytest
from sklearn.decomposition import PCA

import mcpca
from conftest import K, N, P, R


@pytest.fixture
def pre(high_dim):
    X_list, _, _ = high_dim
    return mcpca.pca_reduce(X_list, n_components=P, random_state=0)


def test_pca_reduce_basis_and_scores(high_dim, pre):
    X_list, _, _ = high_dim
    assert (pre.n_pcs, pre.n_features) == (P, 200)
    assert [Z.shape for Z in pre.scores] == [(N, P)] * K
    np.testing.assert_allclose(pre.components @ pre.components.T, np.eye(P), atol=1e-10)
    np.testing.assert_allclose(pre.mean, np.vstack(X_list).mean(axis=0))
    assert np.all(np.diff(pre.explained_variance_ratio) <= 0) and pre.explained_variance_ratio.sum() <= 1
    # scores are the projection onto the stored basis
    np.testing.assert_allclose(np.vstack(pre.scores), np.vstack(pre.transform(X_list)), atol=1e-8)


def test_pca_reduce_matches_scikit_learn(high_dim, pre):
    X_list, _, _ = high_dim
    stacked = np.vstack(X_list)
    pca = PCA(n_components=P, random_state=0).fit(stacked)
    np.testing.assert_allclose(pre.components, pca.components_)
    np.testing.assert_allclose(np.vstack(pre.scores), pca.transform(stacked))


def test_fit_rows_fits_on_a_subset(high_dim):
    X_list, _, _ = high_dim
    stacked = np.vstack(X_list)
    rows = np.random.default_rng(4).choice(len(stacked), 2000, replace=False)
    sub = mcpca.pca_reduce(X_list, n_components=P, random_state=0, fit_rows=rows)
    pca = PCA(n_components=P, random_state=0).fit(stacked[rows])
    np.testing.assert_allclose(sub.components, pca.components_)
    assert [len(Z) for Z in sub.scores] == [N] * K                  # every sample is projected


def test_to_features_and_save_load(pre, tmp_path):
    A_pc = np.linalg.qr(np.random.default_rng(5).standard_normal((P, R)))[0]
    A_features = pre.to_features(A_pc)
    assert A_features.shape == (200, R)
    np.testing.assert_allclose(np.linalg.norm(A_features, axis=0), 1.0)
    with pytest.raises(ValueError):
        pre.to_features(np.ones((P + 1, R)))

    pre.save(tmp_path / "basis.npz")
    basis = mcpca.PCAReduction.load(tmp_path / "basis.npz")
    np.testing.assert_array_equal(basis.to_features(A_pc), A_features)
    assert basis.scores is None


def test_transform_needs_a_list(high_dim, pre):
    with pytest.raises(TypeError):
        pre.transform(high_dim[0][0])


def test_model_with_pca_recovers_components_in_features(high_dim, pre):
    X_list, A_features, _ = high_dim
    model = mcpca.MCPCA(n_components=R, pca=pre, random_state=0, verbose=False).fit(X_list)
    assert model.components_.shape == (200, R) and model.components_pc_.shape == (P, R)
    assert model.n_features_in_ == 200
    assert mcpca.similarity_measures(A_features, model.components_)[0] > 0.98


def test_model_with_pca_matches_the_manual_pipeline(high_dim, pre):
    X_list, _, _ = high_dim
    manual = mcpca.MCPCA(n_components=R, random_state=0, verbose=False).fit(pre.scores)
    model = mcpca.MCPCA(n_components=R, pca=pre, random_state=0, verbose=False).fit(X_list)
    np.testing.assert_allclose(model.components_pc_, manual.components_)
    np.testing.assert_allclose(model.components_, pre.to_features(manual.components_))
    np.testing.assert_allclose(model.loadings_, manual.loadings_)
    for scores in ("joint", "single"):
        np.testing.assert_allclose(np.vstack(model.transform(X_list, scores=scores)),
                                   np.vstack(manual.transform(pre.scores, scores=scores)), atol=1e-8)


def test_model_with_pca_errors(high_dim, pre):
    X_list, _, _ = high_dim
    with pytest.raises(ValueError):
        mcpca.MCPCA(n_components=R, pca=pre, input="tensor", verbose=False).fit(np.zeros((P, P, K)))
    with pytest.raises(ValueError):
        mcpca.MCPCA(n_components=R, pca=pre, verbose=False).fit([X[:, :50] for X in X_list])
