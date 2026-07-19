# ============================================
# pca.py - Principal Component Analysis
# 0 dan NumPy bilan
# ============================================

import numpy as np


class PCA:
    """
    Principal Component Analysis - Faqat NumPy

    QADAMLAR:
    1. Markazlashtirish
    2. Kovariatsiya matritsasi
    3. Eigenvalues va Eigenvectors
    4. Saralash
    5. Komponentalarni tanlash
    """

    def __init__(self, n_components=2):
        """
        Parameters:
        -----------
        n_components : int
            Saqlanadigan komponentalar soni
        """
        self.n_components = n_components
        self.components = None
        self.explained_variance = None
        self.explained_variance_ratio = None
        self.mean = None
        self.X_centered = None  # <-- BU QO'SHILDI

    def fit(self, X):
        """
        PCA ni o'qitish
        """
        # Komponentalar sonini tekshirish va cheklash
        n_features = X.shape[1]
        if self.n_components > n_features:
            self.n_components = n_features

        # 1. Markazlashtirish
        self.mean = np.mean(X, axis=0)
        self.X_centered = X - self.mean  # <-- BU SAQLANADI

        # 2. Kovariatsiya matritsasi
        n_samples = self.X_centered.shape[0]
        cov_matrix = (1 / (n_samples - 1)) * np.dot(self.X_centered.T, self.X_centered)

        # 3. Eigenvalues va Eigenvectors
        eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)

        # Kompleks sonlarni haqiqiy songa o'tkazish
        eigenvalues = np.real(eigenvalues)
        eigenvectors = np.real(eigenvectors)

        # 4. Saralash (kattadan kichikka)
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        # 5. K ta komponentani tanlash
        self.components = eigenvectors[:, :self.n_components]
        self.explained_variance = eigenvalues[:self.n_components]
        self.explained_variance_ratio = eigenvalues[:self.n_components] / np.sum(eigenvalues)

        return self

    def transform(self, X):
        """
        Ma'lumotlarni yangi fazaga o'tkazish
        X_pca = (X - mean) * W
        """
        X_centered = X - self.mean
        return np.dot(X_centered, self.components)

    def fit_transform(self, X):
        """O'qitish va o'tkazish birgalikda"""
        self.fit(X)
        return self.transform(X)

    def inverse_transform(self, X_pca):
        """
        Qayta tiklash (reconstruction)
        X_original ≈ X_pca * W^T + mean
        """
        return np.dot(X_pca, self.components.T) + self.mean

    def get_cumulative_variance(self):
        """Kumulativ varians"""
        return np.cumsum(self.explained_variance_ratio)

    def get_feature_importance(self, feature_names=None):
        """Xususiyatlarning ahamiyati"""
        importance = np.abs(self.components).sum(axis=1)
        importance = importance / np.sum(importance)

        if feature_names is not None:
            return dict(zip(feature_names, importance))
        return importance

    def get_info(self):
        """PCA haqida ma'lumot"""
        info = {
            'n_components': self.n_components,
            'explained_variance': self.explained_variance,
            'explained_variance_ratio': self.explained_variance_ratio,
            'cumulative_variance': self.get_cumulative_variance(),
            'components': self.components,
            'mean': self.mean
        }
        return info

    def print_summary(self):
        """PCA natijalarini chiqarish"""
        print("\n" + "=" * 60)
        print("📊 PCA SUMMARY")
        print("=" * 60)

        print(f"\n✅ PCA ({self.n_components} komponenta):")
        print(f"   - Explained variance ratio:")
        for i, ratio in enumerate(self.explained_variance_ratio):
            print(f"      PC{i + 1}: {ratio:.4f}")

        print(f"\n   - Kumulativ varians: {np.sum(self.explained_variance_ratio):.4f}")

        # X_centered mavjud bo'lsa chiqaramiz
        if self.X_centered is not None:
            print(f"   - X_pca shape: ({self.X_centered.shape[0]}, {self.n_components})")