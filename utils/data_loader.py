# ============================================
# data_loader.py - Dataset loading
# ============================================

import numpy as np


def load_iris_data():
    """Load the Iris dataset."""
    from sklearn.datasets import load_iris
    iris = load_iris()
    return iris.data, iris.target, iris.feature_names, iris.target_names


def load_wine_data():
    """Load the Wine dataset."""
    from sklearn.datasets import load_wine
    wine = load_wine()
    return wine.data, wine.target, wine.feature_names, wine.target_names


def load_breast_cancer_data():
    """Load the Breast Cancer Wisconsin (Diagnostic) dataset."""
    from sklearn.datasets import load_breast_cancer
    cancer = load_breast_cancer()
    return cancer.data, cancer.target, cancer.feature_names, cancer.target_names


def load_digits_data():
    """Load the Digits dataset (8x8 = 64 features)."""
    from sklearn.datasets import load_digits
    digits = load_digits()
    return digits.data, digits.target, digits.feature_names, digits.target_names


def get_dataset(name='iris'):
    """Load a dataset by name: 'iris', 'wine', 'breast_cancer' or 'digits'.

    Returns
    -------
    X, y, feature_names, class_names
    """
    datasets = {
        'iris': load_iris_data,
        'wine': load_wine_data,
        'breast_cancer': load_breast_cancer_data,
        'digits': load_digits_data
    }

    if name in datasets:
        return datasets[name]()
    raise ValueError(f"Unknown dataset '{name}'. Available: {list(datasets.keys())}")


def get_dataset_info(X, y, feature_names, class_names):
    """Print basic information about a dataset."""
    print("\n" + "=" * 60)
    print("DATASET INFO")
    print("=" * 60)

    print(f"\n   - Features: {X.shape[1]}")
    print(f"   - Samples: {X.shape[0]}")
    print(f"   - Classes: {class_names}")
    print(f"   - Feature names: {feature_names}")

    print("\n   Class distribution:")
    for i, name in enumerate(class_names):
        count = np.sum(y == i)
        print(f"      {name}: {count}")

    print("\n   Feature statistics:")
    for i, name in enumerate(feature_names):
        print(f"      {name:20s}: mean={np.mean(X[:, i]):.3f}, std={np.std(X[:, i]):.3f}")
