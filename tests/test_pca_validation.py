"""Contract tests: invalid parameters and inputs raise clear errors."""

import numpy as np
import pytest

from models.pca import PCA

X = np.random.default_rng(0).normal(size=(20, 4))


@pytest.mark.parametrize("n_components", [0, -1, 5, 2.5, "2", True])
def test_invalid_n_components_is_rejected(n_components):
    # n_components=-1 used to be accepted silently (and keep 3 components);
    # values above n_features were silently clipped.
    with pytest.raises(ValueError, match="n_components"):
        PCA(n_components=n_components).fit(X)


def test_n_components_cannot_exceed_n_samples():
    with pytest.raises(ValueError, match="min\\(n_samples, n_features\\)=3"):
        PCA(n_components=4).fit(X[:3])


def test_n_components_none_keeps_all_components():
    pca = PCA(n_components=None).fit(X)
    assert pca.n_components_ == 4
    pca = PCA(n_components=None).fit(X[:3])
    assert pca.n_components_ == 3


def test_numpy_integer_is_accepted():
    assert PCA(n_components=np.int64(2)).fit(X).n_components_ == 2


@pytest.mark.parametrize("method,arg", [
    ("transform", X),
    ("inverse_transform", np.ones((3, 2))),
    ("get_cumulative_variance", None),
    ("get_feature_importance", None),
    ("get_info", None),
    ("print_summary", None),
])
def test_methods_before_fit_raise(method, arg):
    pca = PCA()
    with pytest.raises(RuntimeError, match="not fitted"):
        getattr(pca, method)() if arg is None else getattr(pca, method)(arg)


def test_transform_rejects_wrong_feature_count():
    pca = PCA(n_components=2).fit(X)
    with pytest.raises(ValueError, match="features"):
        pca.transform(np.ones((3, 5)))


def test_inverse_transform_rejects_wrong_component_count():
    pca = PCA(n_components=2).fit(X)
    with pytest.raises(ValueError, match="columns"):
        pca.inverse_transform(np.ones((3, 3)))


@pytest.mark.parametrize("bad", [np.ones(5), np.ones((2, 2, 2)), np.empty((0, 3)),
                                 np.empty((3, 0))])
def test_bad_shapes_raise(bad):
    with pytest.raises(ValueError):
        PCA(n_components=1).fit(bad)


def test_single_sample_raises():
    with pytest.raises(ValueError, match="at least 2 samples"):
        PCA(n_components=1).fit(np.ones((1, 3)))


def test_non_finite_values_raise():
    bad = X.copy()
    bad[0, 0] = np.inf
    with pytest.raises(ValueError, match="NaN or infinite"):
        PCA().fit(bad)


def test_wrong_number_of_feature_names_raises():
    pca = PCA(n_components=2).fit(X)
    with pytest.raises(ValueError, match="feature names"):
        pca.get_feature_importance(["a", "b"])


def test_constant_data_has_zero_explained_variance_ratio():
    pca = PCA(n_components=2).fit(np.ones((5, 3)))
    np.testing.assert_array_equal(pca.explained_variance_ratio_, [0.0, 0.0])


def test_weighted_importance_on_constant_data_raises():
    pca = PCA(n_components=2).fit(np.ones((5, 3)))
    with pytest.raises(ValueError, match="explain no variance"):
        pca.get_feature_importance(weighted=True)
