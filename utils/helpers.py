# ============================================
# utils.py - Yordamchi funksiyalar
# ============================================

import numpy as np


def standardize_custom(X):
    """
    Standartlashtirish (StandardScaler)
    X_scaled = (X - mean) / std
    """
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std = np.where(std == 0, 1, std)  # 0 ga bo'linmaslik uchun
    return (X - mean) / std


def minmax_scale_custom(X):
    """
    Min-Max skalalash
    X_scaled = (X - min) / (max - min)
    """
    min_val = np.min(X, axis=0)
    max_val = np.max(X, axis=0)
    return (X - min_val) / (max_val - min_val + 1e-10)


def train_test_split_custom(X, y, test_size=0.2, random_state=42):
    """
    Train/test bo'lish
    """
    np.random.seed(random_state)
    n = len(X)
    indices = np.random.permutation(n)
    test_n = int(n * test_size)

    test_idx = indices[:test_n]
    train_idx = indices[test_n:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def confusion_matrix_custom(y_true, y_pred):
    """
    Confusion matrix hisoblash
    """
    unique_classes = np.unique(np.concatenate([y_true, y_pred]))
    n_classes = len(unique_classes)
    cm = np.zeros((n_classes, n_classes), dtype=int)

    for true, pred in zip(y_true, y_pred):
        cm[true][pred] += 1

    return cm, unique_classes


def accuracy_per_class(y_true, y_pred, class_names):
    """
    Har bir klass uchun aniqlik
    """
    results = {}
    for i, name in enumerate(class_names):
        mask = (y_true == i)
        if np.sum(mask) > 0:
            acc = np.mean(y_pred[mask] == y_true[mask])
            results[name] = acc
    return results


def print_dataset_stats(X, y, feature_names, class_names):
    """
    Dataset statistikasini chiqarish
    """
    print("\n" + "=" * 60)
    print("📊 DATASET STATISTIKASI")
    print("=" * 60)

    print(f"\n   - Xususiyatlar soni: {X.shape[1]}")
    print(f"   - Ma'lumotlar soni: {X.shape[0]}")
    print(f"   - Klasslar: {class_names}")

    print(f"\n   Har bir klass:")
    for i, name in enumerate(class_names):
        count = np.sum(y == i)
        print(f"      {name}: {count} ta ({count / X.shape[0] * 100:.1f}%)")

    print(f"\n   Xususiyatlar:")
    for i, name in enumerate(feature_names):
        print(f"      {name:20s}: min={np.min(X[:, i]):.3f}, "
              f"max={np.max(X[:, i]):.3f}, "
              f"mean={np.mean(X[:, i]):.3f}, "
              f"std={np.std(X[:, i]):.3f}")