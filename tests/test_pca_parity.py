"""The SVD-based PCA must agree with scikit-learn's PCA."""

import numpy as np
import pytest
from sklearn import datasets
from sklearn.decomposition import PCA as SkPCA

from models.pca import PCA
from utils.helpers import standardize_custom


def _load(name, standardise):
    X = getattr(datasets, f"load_{name}")().data
    return standardize_custom(X) if standardise else X


DATA = [("iris", True), ("iris", False), ("wine", True), ("breast_cancer", True),
        ("digits", False)]


def _align_signs(ours, ref):
    """Flip each row of ``ours`` to point in the same direction as ``ref``."""
    signs = np.sign(np.sum(ours * ref, axis=1, keepdims=True))
    return ours * signs


@pytest.mark.parametrize("name,standardise", DATA)
def test_explained_variance_matches_sklearn(name, standardise):
    X = _load(name, standardise)
    k = min(X.shape) if name != "digits" else 20
    ours = PCA(n_components=k).fit(X)
    ref = SkPCA(n_components=k, svd_solver="full").fit(X)
    np.testing.assert_allclose(ours.explained_variance_ratio_, ref.explained_variance_ratio_,
                               rtol=0, atol=1e-10)
    np.testing.assert_allclose(ours.explained_variance_, ref.explained_variance_, rtol=1e-10)
    np.testing.assert_allclose(ours.singular_values_, ref.singular_values_, rtol=1e-10)
    np.testing.assert_allclose(ours.mean_, ref.mean_)


@pytest.mark.parametrize("name,standardise", DATA)
def test_components_match_sklearn_up_to_sign(name, standardise):
    X = _load(name, standardise)
    k = 3
    ours = PCA(n_components=k).fit(X)
    ref = SkPCA(n_components=k, svd_solver="full").fit(X)
    np.testing.assert_allclose(_align_signs(ours.components_, ref.components_),
                               ref.components_, atol=1e-8)
    # Projections agree up to the same per-component sign.
    signs = np.sign(np.sum(ours.components_ * ref.components_, axis=1))
    np.testing.assert_allclose(ours.transform(X) * signs, ref.transform(X), atol=1e-8)


@pytest.mark.parametrize("name,standardise", DATA)
def test_reconstruction_matches_sklearn(name, standardise):
    X = _load(name, standardise)
    ours = PCA(n_components=2).fit(X)
    ref = SkPCA(n_components=2, svd_solver="full").fit(X)
    np.testing.assert_allclose(ours.inverse_transform(ours.transform(X)),
                               ref.inverse_transform(ref.transform(X)), atol=1e-8)


@pytest.mark.parametrize("duplicated", [[0], [0, 1]])
def test_components_are_orthonormal_with_duplicated_columns(duplicated):
    # Rank-deficient data. With two duplicated columns the zero eigenvalue is
    # repeated, and the previous np.linalg.eig version returned axes with
    # max |W W^T - I| of about 0.6.
    X = datasets.load_iris().data
    X_dup = np.column_stack([X, X[:, duplicated]])
    k = X_dup.shape[1]
    pca = PCA(n_components=k).fit(X_dup)
    W = pca.components_
    np.testing.assert_allclose(W @ W.T, np.eye(k), atol=1e-10)
    ref = SkPCA(n_components=k, svd_solver="full").fit(X_dup)
    np.testing.assert_allclose(pca.explained_variance_ratio_, ref.explained_variance_ratio_,
                               atol=1e-10)
    assert np.all(pca.explained_variance_ratio_[4:] < 1e-12)


def test_sign_convention_is_deterministic():
    X = _load("wine", True)
    pca = PCA(n_components=5).fit(X)
    W = pca.components_
    # Largest-magnitude loading of every component is positive.
    assert np.all(W[np.arange(5), np.abs(W).argmax(axis=1)] > 0)
    # Refitting, or fitting on shuffled rows, gives the same axes.
    again = PCA(n_components=5).fit(X)
    np.testing.assert_array_equal(W, again.components_)
    shuffled = X[np.random.default_rng(0).permutation(len(X))]
    np.testing.assert_allclose(PCA(n_components=5).fit(shuffled).components_, W, atol=1e-10)


def test_full_rank_reconstruction_is_exact():
    X = _load("iris", False)
    pca = PCA(n_components=4).fit(X)
    np.testing.assert_allclose(pca.inverse_transform(pca.transform(X)), X, atol=1e-10)
    assert pca.get_cumulative_variance()[-1] == pytest.approx(1.0)


def test_legacy_attributes_are_kept():
    X = _load("iris", True)
    pca = PCA(n_components=2).fit(X)
    assert pca.components.shape == (4, 2)
    np.testing.assert_array_equal(pca.components, pca.components_.T)
    np.testing.assert_array_equal(pca.explained_variance_ratio, pca.explained_variance_ratio_)
    np.testing.assert_array_equal(pca.explained_variance, pca.explained_variance_)
    np.testing.assert_array_equal(pca.mean, pca.mean_)
    np.testing.assert_allclose(pca.X_centered, X - X.mean(axis=0))
    np.testing.assert_allclose(pca.fit_transform(X), pca.transform(X))


def test_feature_importance_sums_to_one():
    X = _load("iris", True)
    pca = PCA(n_components=2).fit(X)
    names = ["a", "b", "c", "d"]
    importance = pca.get_feature_importance(names)
    assert list(importance) == names
    assert sum(importance.values()) == pytest.approx(1.0)
    expected = np.abs(pca.components).sum(axis=1)
    np.testing.assert_allclose(list(importance.values()), expected / expected.sum())


def test_variance_weighted_importance():
    X = _load("iris", True)
    pca = PCA(n_components=2).fit(X)
    weighted = pca.get_feature_importance(weighted=True)
    expected = (pca.explained_variance_ratio_[:, None] * pca.components_**2).sum(axis=0)
    np.testing.assert_allclose(weighted, expected / expected.sum())
    # With all components kept every standardised feature carries the same variance.
    full = PCA(n_components=4).fit(X).get_feature_importance(weighted=True)
    np.testing.assert_allclose(full, np.full(4, 0.25), atol=1e-12)
