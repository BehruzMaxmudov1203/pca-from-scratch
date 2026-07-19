# ============================================
# data_loader.py - Ma'lumotlarni yuklash
# ============================================

import numpy as np

def load_iris_data():
    """Iris dataset ni yuklash"""
    from sklearn.datasets import load_iris
    iris = load_iris()
    return iris.data, iris.target, iris.feature_names, iris.target_names

def load_wine_data():
    """Wine dataset ni yuklash"""
    from sklearn.datasets import load_wine
    wine = load_wine()
    return wine.data, wine.target, wine.feature_names, wine.target_names

def load_breast_cancer_data():
    """Breast Cancer dataset ni yuklash"""
    from sklearn.datasets import load_breast_cancer
    cancer = load_breast_cancer()
    return cancer.data, cancer.target, cancer.feature_names, cancer.target_names

def load_digits_data():
    """Digits dataset ni yuklash (8x8 = 64 xususiyat)"""
    from sklearn.datasets import load_digits
    digits = load_digits()
    return digits.data, digits.target, digits.feature_names, digits.target_names


def get_dataset(name='iris'):
    """Dataset ni nomi bo'yicha yuklash"""
    datasets = {
        'iris': load_iris_data,
        'wine': load_wine_data,
        'breast_cancer': load_breast_cancer_data,
        'digits': load_digits_data
    }

    if name in datasets:
        return datasets[name]()
    else:
        raise ValueError(f"Dataset '{name}' topilmadi. Mavjud: {list(datasets.keys())}")


def get_dataset_info(X, y, feature_names, class_names):
    """Dataset haqida ma'lumot"""
    print("\n" + "=" * 60)
    print(f"📊 DATASET INFO")
    print("=" * 60)

    print(f"\n   - Xususiyatlar: {X.shape[1]} ta")
    print(f"   - Ma'lumotlar: {X.shape[0]} ta")
    print(f"   - Klasslar: {class_names}")
    print(f"   - Feature names: {feature_names}")

    print(f"\n   Klasslar taqsimoti:")
    for i, name in enumerate(class_names):
        count = np.sum(y == i)
        print(f"      {name}: {count} ta")

    print(f"\n   Xususiyatlar statistikasi:")
    for i, name in enumerate(feature_names):
        print(f"      {name:20s}: mean={np.mean(X[:, i]):.3f}, std={np.std(X[:, i]):.3f}")

    