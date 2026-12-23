# ============================================
# helpers.py - Helper functions
# ============================================

import numpy as np


def standardize_custom(X):
    """
    Standardisation (z-score), like scikit-learn's StandardScaler:
    X_scaled = (X - mean) / std
    """
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std = np.where(std == 0, 1, std)  # avoid division by zero for constant features
    return (X - mean) / std
