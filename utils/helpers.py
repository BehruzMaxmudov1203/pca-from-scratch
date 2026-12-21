# ============================================
# helpers.py - Yordamchi funksiyalar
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
