"""similarity_measures (Ascore) and plot_B."""
import numpy as np
import pandas as pd
import pytest

import mcpca
from conftest import K, R


def test_similarity_ignores_order_sign_and_scale(truth):
    A, _ = truth
    perm = np.array([2, 0, 1])
    A_hat = A[:, perm] * np.array([-1.0, 3.0, -0.5])
    for matching in ("greedy", "global", "nonexclusive"):
        score, sims, matched = mcpca.similarity_measures(A, A_hat, matching=matching)
        assert score == pytest.approx(1.0)
        np.testing.assert_allclose(sims, 1.0)
        np.testing.assert_array_equal(perm[matched], np.arange(R))


def test_similarity_of_unrelated_components_is_low():
    rng = np.random.default_rng(6)
    score, sims, _ = mcpca.similarity_measures(rng.standard_normal((500, R)), rng.standard_normal((500, R)))
    assert score < 0.2 and np.all((sims >= 0) & (sims <= 1))


def test_greedy_and_global_matching_differ():
    # |cosines|: reference 0 -> (0.66, 0.60), reference 1 -> (0.75, 0.10)
    A_ref = np.eye(3)[:, :2]
    A_hat = np.array([[0.8, 0.9, 0.0], [0.6, 0.1, 0.794]]).T
    np.testing.assert_array_equal(mcpca.similarity_measures(A_ref, A_hat, "greedy")[2], [0, 1])
    np.testing.assert_array_equal(mcpca.similarity_measures(A_ref, A_hat, "global")[2], [1, 0])


def test_similarity_with_fewer_estimated_components(truth):
    A, _ = truth
    _, sims, _ = mcpca.similarity_measures(A, A[:, :2], matching="nonexclusive")
    assert sims.shape == (R,) and sims[:2] == pytest.approx([1.0, 1.0])
    with pytest.raises(ValueError):
        mcpca.similarity_measures(A, A[:, :2])                       # greedy needs enough columns
    with pytest.raises(ValueError):
        mcpca.similarity_measures(A, A, matching="unknown")


def drawn(ax):
    return np.asarray(ax.images[0].get_array())


def test_plot_B_raw_and_scaled(truth):
    _, B = truth
    np.testing.assert_allclose(drawn(mcpca.plot_B(B)), B)
    np.testing.assert_allclose(drawn(mcpca.plot_B(B, normalize="component")).max(axis=0), 1.0)
    np.testing.assert_allclose(drawn(mcpca.plot_B(B, normalize="context")).max(axis=1), 1.0)
    assert mcpca.plot_B(B, normalize="component").images[0].get_clim() == (0, 1)
    with pytest.raises(ValueError):
        mcpca.plot_B(B, normalize="row")


def test_plot_B_zscore_and_color_range(truth):
    _, B = truth
    Z = drawn(mcpca.plot_B(B, normalize="zscore"))
    np.testing.assert_allclose(Z, (B - B.mean(axis=0)) / B.std(axis=0, ddof=1))
    assert mcpca.plot_B(B, normalize="zscore").images[0].get_clim() == (Z.min(), Z.max())
    assert mcpca.plot_B(B, normalize="zscore", vmin=-0.2, vmax=2).images[0].get_clim() == (-0.2, 2)
    assert mcpca.plot_B(B, vmax=1.5).images[0].get_clim() == (0, 1.5)


def test_plot_B_sort_by_total_loading(truth):
    _, B = truth
    order = np.argsort(-B.sum(axis=0), kind="stable")
    ax = mcpca.plot_B(B, sort=True)
    np.testing.assert_allclose(drawn(ax), B[:, order])
    assert [t.get_text() for t in ax.get_xticklabels()] == [str(j + 1) for j in order]
    frame = pd.DataFrame(B, columns=["F1", "F2", "F3"])
    ax = mcpca.plot_B(frame, sort=True, normalize="component")
    assert [t.get_text() for t in ax.get_xticklabels()] == [f"F{j + 1}" for j in order]
    np.testing.assert_allclose(drawn(ax).max(axis=0), 1.0)


def test_plot_B_labels_from_a_dataframe(truth):
    _, B = truth
    frame = pd.DataFrame(B, index=[f"ctx{i}" for i in range(K)], columns=["F1", "F2", "F3"])
    ax = mcpca.plot_B(frame)
    assert [t.get_text() for t in ax.get_yticklabels()] == list(frame.index)
    assert [t.get_text() for t in ax.get_xticklabels()] == list(frame.columns)
