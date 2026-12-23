# ============================================
# main.py - PCA on the Iris dataset
# ============================================

import argparse
import json
import os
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


def _rounded(values, ndigits=6):
    return [round(float(v), ndigits) for v in np.atleast_1d(values)]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="PCA from scratch on the Iris dataset.")
    parser.add_argument('--plots-dir', default='plots',
                        help="directory for the PNG plots (default: plots)")
    parser.add_argument('--metrics-file', default=os.path.join('reports', 'metrics.json'),
                        help="where to write the computed numbers (default: reports/metrics.json)")
    parser.add_argument('--no-plots', action='store_true', help="skip plotting")
    return parser.parse_args(argv)


def build_metrics_report(feature_names, X, pcas, mses, importance, importance_weighted):
    """Every number reported in the README, as a JSON-serialisable dictionary."""
    pca_all = pcas[X.shape[1]]
    return {
        'dataset': {
            'name': 'iris',
            'source': 'scikit-learn bundled dataset (sklearn.datasets.load_iris)',
            'n_samples': int(X.shape[0]),
            'n_features': int(X.shape[1]),
            'feature_names': list(feature_names),
        },
        'preprocessing': 'z-score standardisation of all samples (population std); '
                         'PCA is unsupervised and no train/test split is used',
        'method': 'SVD of the mean-centred data; variances S**2 / (n - 1)',
        'explained_variance_ratio': _rounded(pca_all.explained_variance_ratio_),
        'cumulative_explained_variance_ratio': _rounded(pca_all.get_cumulative_variance()),
        'explained_variance': _rounded(pca_all.explained_variance_),
        'components': {
            str(k): {
                'cumulative_explained_variance_ratio': round(
                    float(np.sum(pca.explained_variance_ratio_)), 6),
                'reconstruction_mse': round(float(mses[k]), 6),
            }
            for k, pca in sorted(pcas.items())
        },
        'loadings_2d': {
            f'PC{i + 1}': dict(zip(feature_names, _rounded(row), strict=True))
            for i, row in enumerate(pcas[2].components_)
        },
        'feature_importance_2d': {
            'sum_abs_loadings': {k: round(float(v), 6) for k, v in importance.items()},
            'variance_weighted': {k: round(float(v), 6) for k, v in importance_weighted.items()},
        },
    }


def main(argv=None):
    """Run PCA on the standardised Iris dataset, write metrics and plot the results."""
    args = parse_args(argv)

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

    # Feature importance: two definitions, see PCA.get_feature_importance
    importance = pca_2d.get_feature_importance(feature_names)
    importance_weighted = pca_2d.get_feature_importance(feature_names, weighted=True)
    print("\n   Feature importance (2D PCA):")
    print(f"      {'feature':20s}  {'sum |loadings|':>14s}  {'variance-weighted':>17s}")
    for name in feature_names:
        print(f"      {name:20s}  {importance[name]:14.4f}  {importance_weighted[name]:17.4f}")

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
    X_pca_4d = pca_4d.fit_transform(X_scaled)
    pca_4d.print_summary()

    # ============================================
    # 6. Reconstruction test
    # ============================================
    print("\n6. Reconstruction test (2D PCA):")

    X_reconstructed = pca_2d.inverse_transform(X_pca_2d)
    mse = np.mean((X_scaled - X_reconstructed) ** 2)
    mses = {
        2: mse,
        3: np.mean((X_scaled - pca_3d.inverse_transform(X_pca_3d)) ** 2),
        4: np.mean((X_scaled - pca_4d.inverse_transform(X_pca_4d)) ** 2),
    }
    print(f"   - MSE (mean squared error): {mse:.6f}")

    print("\n   First 3 samples (standardised):")
    print("   Original:")
    print(f"   {X_scaled[:3].round(3)}")
    print("\n   Reconstructed (2D PCA):")
    print(f"   {X_reconstructed[:3].round(3)}")

    # ============================================
    # 7. Metrics file and plots
    # ============================================
    report = build_metrics_report(feature_names, X_scaled, {2: pca_2d, 3: pca_3d, 4: pca_4d},
                                  mses, importance, importance_weighted)
    metrics_dir = os.path.dirname(args.metrics_file)
    if metrics_dir:
        os.makedirs(metrics_dir, exist_ok=True)
    with open(args.metrics_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    print(f"\nMetrics written to {args.metrics_file}")

    if not args.no_plots:
        plot_all_pca_results(
            pca_2d, pca_3d,
            X_pca_2d, X_pca_3d,
            y, class_names, feature_names,
            X_scaled, X_reconstructed,
            save_dir=args.plots_dir,
            show_plots=False  # do not open blocking plot windows
        )

    # ============================================
    # 8. Summary
    # ============================================
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    def pct(value):
        return f"{100 * value:.2f}%"

    ranking = sorted(importance, key=importance.get, reverse=True)
    ranking_weighted = sorted(importance_weighted, key=importance_weighted.get, reverse=True)
    print(f"""
PCA RESULTS (Iris dataset, standardised features):

   1. 2D PCA (4D -> 2D):
      - Explained variance ratio: {pca_2d.explained_variance_ratio_.round(4)}
      - Cumulative explained variance: {pct(np.sum(pca_2d.explained_variance_ratio_))}
      - Reconstruction MSE: {mses[2]:.6f}

   2. 3D PCA (4D -> 3D):
      - Explained variance ratio: {pca_3d.explained_variance_ratio_.round(4)}
      - Cumulative explained variance: {pct(np.sum(pca_3d.explained_variance_ratio_))}
      - Reconstruction MSE: {mses[3]:.6f}

   3. 4D PCA (all components):
      - Explained variance ratio: {pca_4d.explained_variance_ratio_.round(4)}
      - Cumulative explained variance: {pct(np.sum(pca_4d.explained_variance_ratio_))}
      - Reconstruction MSE: {mses[4]:.6f}

FEATURE RANKING (2D PCA):
   - by sum of |loadings| (PC1 and PC2 weighted equally): {', '.join(ranking)}
   - by share of retained variance (variance-weighted):  {', '.join(ranking_weighted)}

PCA STEPS (as implemented in models/pca.py):
   1. Centre:   X_c = X - mean(X)
   2. SVD:      X_c = U S V^T; the rows of V^T are the eigenvectors of the
                covariance matrix C = X_c^T X_c / (n - 1)
   3. Variance: S_i^2 / (n - 1) (the eigenvalues of C), already sorted
                in descending order
   4. Project:  X_pca = X_c W_k, where W_k holds the first k axes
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
