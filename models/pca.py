"""Principal Component Analysis implemented with NumPy.

The principal axes are computed with a singular value decomposition (SVD) of
the mean-centred data matrix ``X_c = U S V^T``:

* the rows of ``V^T`` are the principal axes (the eigenvectors of the sample
  covariance matrix ``X_c^T X_c / (n - 1)``);
* ``S**2 / (n - 1)`` are the corresponding variances (its eigenvalues).

Working on ``X_c`` directly avoids forming the covariance matrix, returns
orthonormal axes even for rank-deficient data (for example duplicated
columns) and never produces complex numbers, unlike a general eigensolver
such as ``np.linalg.eig``.
"""

import numbers

import numpy as np


class PCA:
    """Principal Component Analysis.

    Parameters
    ----------
    n_components : int or None, default=2
        Number of principal components to keep. ``None`` keeps
        ``min(n_samples, n_features)`` components. Must be between 1 and
        ``min(n_samples, n_features)``.

    Attributes
    ----------
    components_ : ndarray of shape (n_components, n_features)
        Principal axes (one per row, unit length, mutually orthogonal).
        The sign of each axis is fixed so that its largest-magnitude loading
        is positive, which makes the result deterministic.
    explained_variance_ : ndarray of shape (n_components,)
        Variance of the data along each axis (``ddof=1``).
    explained_variance_ratio_ : ndarray of shape (n_components,)
        Share of the total variance explained by each axis.
    singular_values_ : ndarray of shape (n_components,)
    mean_ : ndarray of shape (n_features,)
    n_components_ : int
    n_features_in_ : int

    The attributes of earlier versions are kept: ``components`` (shape
    ``(n_features, n_components)``, i.e. ``components_.T``),
    ``explained_variance``, ``explained_variance_ratio``, ``mean`` and
    ``X_centered``.
    """

    def __init__(self, n_components=2):
        self.n_components = n_components
        self.components = None
        self.explained_variance = None
        self.explained_variance_ratio = None
        self.mean = None
        self.X_centered = None

    # ------------------------------------------------------------------ #
    # Fitting and transforming
    # ------------------------------------------------------------------ #
    def _resolve_n_components(self, n_samples, n_features):
        max_components = min(n_samples, n_features)
        k = self.n_components
        if k is None:
            return max_components
        if isinstance(k, bool) or not isinstance(k, numbers.Integral):
            raise ValueError(f"n_components must be an integer or None, got {k!r}")
        if not 1 <= k <= max_components:
            raise ValueError(
                f"n_components={k} must be between 1 and min(n_samples, n_features)="
                f"{max_components}"
            )
        return int(k)

    def fit(self, X):
        """Fit the principal axes on ``X`` of shape (n_samples, n_features)."""
        X = _as_2d_float_array(X)
        n_samples, n_features = X.shape
        if n_samples < 2:
            raise ValueError("PCA needs at least 2 samples to estimate variance")
        k = self._resolve_n_components(n_samples, n_features)

        # 1. Centre the data.
        self.mean_ = X.mean(axis=0)
        X_centered = X - self.mean_

        # 2. SVD of the centred data (economy size).
        _, S, Vt = np.linalg.svd(X_centered, full_matrices=False)

        # 3. Deterministic signs: the largest |loading| of each axis is positive.
        max_abs_idx = np.argmax(np.abs(Vt), axis=1)
        signs = np.sign(Vt[np.arange(Vt.shape[0]), max_abs_idx])
        signs[signs == 0] = 1.0
        Vt = Vt * signs[:, None]

        # 4. Variances; singular values are already sorted in descending order.
        variances = S**2 / (n_samples - 1)
        total_variance = variances.sum()

        self.components_ = Vt[:k]
        self.singular_values_ = S[:k]
        self.explained_variance_ = variances[:k]
        if total_variance > 0:
            self.explained_variance_ratio_ = variances[:k] / total_variance
        else:  # constant data: no variance to explain
            self.explained_variance_ratio_ = np.zeros(k)
        self.n_components_ = k
        self.n_features_in_ = n_features
        self.n_samples_ = n_samples

        # Attribute names used by earlier versions.
        self.components = self.components_.T
        self.explained_variance = self.explained_variance_
        self.explained_variance_ratio = self.explained_variance_ratio_
        self.mean = self.mean_
        self.X_centered = X_centered
        return self

    def _check_is_fitted(self):
        if getattr(self, "components_", None) is None:
            raise RuntimeError("This PCA instance is not fitted yet; call fit(X) first.")

    def transform(self, X):
        """Project ``X`` onto the principal axes: ``(X - mean) @ components_.T``."""
        self._check_is_fitted()
        X = _as_2d_float_array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but PCA was fitted with "
                f"{self.n_features_in_} features"
            )
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        """Fit on ``X`` and return its projection."""
        return self.fit(X).transform(X)

    def inverse_transform(self, X_pca):
        """Map projected data back to the original space.

        ``X_reconstructed = X_pca @ components_ + mean``; exact when all
        components are kept, a least-squares approximation otherwise.
        """
        self._check_is_fitted()
        X_pca = _as_2d_float_array(X_pca)
        if X_pca.shape[1] != self.n_components_:
            raise ValueError(
                f"X_pca has {X_pca.shape[1]} columns, expected {self.n_components_}"
            )
        return X_pca @ self.components_ + self.mean_

    # ------------------------------------------------------------------ #
    # Summaries
    # ------------------------------------------------------------------ #
    def get_cumulative_variance(self):
        """Cumulative explained variance ratio."""
        self._check_is_fitted()
        return np.cumsum(self.explained_variance_ratio_)

    def get_feature_importance(self, feature_names=None, weighted=False):
        """Contribution of each original feature to the retained components.

        Parameters
        ----------
        feature_names : sequence of str, optional
            If given, a ``{name: score}`` dict is returned, otherwise an array.
        weighted : bool, default=False
            ``False`` (the original definition): the sum of the absolute
            loadings ``|components_|`` over the retained components,
            normalised to sum to 1. Every component counts equally, whatever
            its explained variance.
            ``True``: the share of the retained variance attributable to each
            feature, ``sum_k ratio_k * loading_kj**2`` normalised to sum to 1.

        Returns
        -------
        dict or ndarray of shape (n_features,)
            Scores that sum to 1, in the original feature order.
        """
        self._check_is_fitted()
        if weighted:
            importance = (self.explained_variance_ratio_[:, None] * self.components_**2).sum(axis=0)
        else:
            importance = np.abs(self.components_).sum(axis=0)
        total = np.sum(importance)
        if total == 0:
            raise ValueError(
                "Feature importance is undefined: the retained components explain no variance."
            )
        importance = importance / total

        if feature_names is not None:
            if len(feature_names) != self.n_features_in_:
                raise ValueError(
                    f"Expected {self.n_features_in_} feature names, got {len(feature_names)}"
                )
            return dict(zip(feature_names, importance, strict=True))
        return importance

    def get_info(self):
        """Fitted attributes as a dictionary."""
        self._check_is_fitted()
        return {
            'n_components': self.n_components_,
            'explained_variance': self.explained_variance_,
            'explained_variance_ratio': self.explained_variance_ratio_,
            'cumulative_variance': self.get_cumulative_variance(),
            'components': self.components,
            'mean': self.mean_,
        }

    def print_summary(self):
        """Print the explained variance of each retained component."""
        self._check_is_fitted()
        print("\n" + "=" * 60)
        print("PCA SUMMARY")
        print("=" * 60)

        print(f"\nPCA ({self.n_components_} components):")
        print("   - Explained variance ratio:")
        for i, ratio in enumerate(self.explained_variance_ratio_):
            print(f"      PC{i + 1}: {ratio:.4f}")

        print(f"\n   - Cumulative explained variance: {np.sum(self.explained_variance_ratio_):.4f}")
        print(f"   - Projected data shape: ({self.n_samples_}, {self.n_components_})")


def _as_2d_float_array(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(
            f"Expected a 2-D array of shape (n_samples, n_features), got shape {X.shape}"
        )
    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError(f"Expected a non-empty 2-D array, got shape {X.shape}")
    if not np.all(np.isfinite(X)):
        raise ValueError("Input contains NaN or infinite values")
    return X
