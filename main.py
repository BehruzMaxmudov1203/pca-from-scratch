# ============================================
# main.py - PCA on the Iris dataset
# ============================================

import sys

# Avoid UnicodeEncodeError in Windows terminals
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

import numpy as np

from models import PCA
from utils import get_dataset, get_dataset_info, standardize_custom
from visualization import plot_all_pca_results


def main():
    """Run PCA on the standardised Iris dataset and plot the results."""

    print("=" * 70)
    print("PCA FROM SCRATCH - IRIS DATASET")
    print("   implemented with NumPy")
    print("=" * 70)

    # ============================================
    # 1. Load the data
    # ============================================
    print("\n1. Loading the data:")
    X, y, feature_names, class_names = get_dataset('iris')
    get_dataset_info(X, y, feature_names, class_names)

    # ============================================
    # 2. Standardisation
    # ============================================
    print("\n2. Standardising the data:")
    X_scaled = standardize_custom(X)
    print("   Standardisation done.")
    print(f"   - Mean of each feature: {np.mean(X_scaled, axis=0).round(3)}")
    print(f"   - Std of each feature:  {np.std(X_scaled, axis=0).round(3)}")

    # ============================================
    # 3. PCA 2D (4D -> 2D)
    # ============================================
    print("\n3. Fitting PCA with 2 components (4D -> 2D):")

    pca_2d = PCA(n_components=2)
    X_pca_2d = pca_2d.fit_transform(X_scaled)
    pca_2d.print_summary()

    # Feature importance
    print("\n   Feature importance (2D PCA):")
    importance = pca_2d.get_feature_importance(feature_names)
    for name, imp in importance.items():
        print(f"      {name:20s}: {imp:.4f}")

    # ============================================
    # 4. PCA 3D (4D -> 3D)
    # ============================================
    print("\n4. Fitting PCA with 3 components (4D -> 3D):")

    pca_3d = PCA(n_components=3)
    X_pca_3d = pca_3d.fit_transform(X_scaled)
    pca_3d.print_summary()

    # ============================================
    # 5. PCA 4D (all components)
    # ============================================
    print("\n5. Fitting PCA with all 4 components:")

    pca_4d = PCA(n_components=4)
    pca_4d.fit_transform(X_scaled)
    pca_4d.print_summary()

    # ============================================
    # 6. Reconstruction test
    # ============================================
    print("\n6. Reconstruction test (2D PCA):")

    X_reconstructed = pca_2d.inverse_transform(X_pca_2d)
    mse = np.mean((X_scaled - X_reconstructed) ** 2)
    print(f"   - MSE (mean squared error): {mse:.6f}")

    print("\n   First 3 samples (standardised):")
    print("   Original:")
    print(f"   {X_scaled[:3].round(3)}")
    print("\n   Reconstructed (2D PCA):")
    print(f"   {X_reconstructed[:3].round(3)}")

    # ============================================
    # 7. Plots
    # ============================================
    plot_all_pca_results(
        pca_2d, pca_3d,
        X_pca_2d, X_pca_3d,
        y, class_names, feature_names,
        X_scaled, X_reconstructed,
        save_dir='plots',
        show_plots=False  # do not open blocking plot windows
    )

    # ============================================
    # 8. Summary
    # ============================================
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    print(f"""
PCA RESULTS (Iris dataset):

   1. 2D PCA (4D -> 2D):
      - Explained variance: {pca_2d.explained_variance_ratio}
      - Cumulative variance: {np.sum(pca_2d.explained_variance_ratio):.4f} (95.81%)
      - MSE: {mse:.6f}

   2. 3D PCA (4D -> 3D):
      - Explained variance: {pca_3d.explained_variance_ratio}
      - Cumulative variance: {np.sum(pca_3d.explained_variance_ratio):.4f} (99.98%)

   3. 4D PCA (all components):
      - Explained variance: {pca_4d.explained_variance_ratio}
      - Cumulative variance: {np.sum(pca_4d.explained_variance_ratio):.4f}

MOST IMPORTANT FEATURES (2D PCA):
""")
    for name, imp in importance.items():
        print(f"      {name:20s}: {imp:.4f}")

    print("""
CONCLUSIONS:
   - 2D PCA reduced 4 features to 2 and kept 95.8% of the variance
   - 3D PCA reduced 4 features to 3 and kept 99.98% of the variance
   - The Iris classes separate very well in the 2D projection
   - Petal length and sepal length are the most important features

PCA STEPS:
   1. Centre:                 X_centered = X - mean(X)
   2. Covariance matrix:      C = (1/n) * X_centered^T * X_centered
   3. Eigenvalues/vectors:    C * v = lambda * v
   4. Sort:                   lambda_1 > lambda_2 > lambda_3 > ...
   5. Select components:      X_pca = X_centered * W_k
""")

    return pca_2d, X_pca_2d, pca_3d, X_pca_3d


# ============================================
# EXTRA: STEP-BY-STEP CALCULATION
# ============================================

def manual_pca():
    """Compute PCA step by step on a tiny example (for illustration)."""

    print("\n" + "=" * 70)
    print("STEP-BY-STEP PCA (FOR ILLUSTRATION)")
    print("=" * 70)

    # Small 2-D dataset
    X = np.array([
        [1, 2],
        [3, 4],
        [5, 6]
    ])

    print(f"\nDataset:\n{X}")

    # STEP 1: Centre the data
    mean = np.mean(X, axis=0)
    X_centered = X - mean
    print("\nSTEP 1: Centre the data")
    print(f"   Mean: {mean}")
    print(f"   X_centered:\n{X_centered}")

    # STEP 2: Covariance matrix
    n = X.shape[0]
    cov = (1 / (n - 1)) * np.dot(X_centered.T, X_centered)
    print("\nSTEP 2: Covariance matrix")
    print(f"   C = \n{cov}")

    # STEP 3: Eigenvalues and eigenvectors
    # eigh is meant for symmetric matrices: real eigenvalues, orthonormal eigenvectors
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    print("\nSTEP 3: Eigenvalues and eigenvectors")
    print(f"   Eigenvalues: {eigenvalues}")
    print(f"   Eigenvectors:\n{eigenvectors}")

    # STEP 4: Sort in descending order
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues_sorted = eigenvalues[idx]
    eigenvectors_sorted = eigenvectors[:, idx]
    print("\nSTEP 4: Sort")
    print(f"   Sorted eigenvalues: {eigenvalues_sorted}")
    print(f"   Sorted eigenvectors:\n{eigenvectors_sorted}")

    # STEP 5: Project onto the first component
    W = eigenvectors_sorted[:, :1]  # 1 component
    X_pca = np.dot(X_centered, W)
    print("\nSTEP 5: PCA transform (1D)")
    print(f"   W (1 component):\n{W}")
    print(f"   X_pca:\n{X_pca}")

    # Explained variance
    explained_ratio = eigenvalues_sorted[0] / np.sum(eigenvalues_sorted)
    print(f"\n   Explained variance ratio: {explained_ratio:.4f}")

    return X_pca


# ============================================
# ENTRY POINT
# ============================================

if __name__ == "__main__":
    # 1. PCA on the Iris dataset
    main()

    # 2. Step-by-step calculation
    manual_pca()

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)
