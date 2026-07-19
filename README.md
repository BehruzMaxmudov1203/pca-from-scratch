# 🌺 PCA From Scratch — with NumPy

> **Principal Component Analysis** implemented from scratch using only NumPy — no sklearn for the algorithm itself. Applied on the Iris dataset with full visualizations.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![NumPy](https://img.shields.io/badge/NumPy-only-orange?logo=numpy)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📖 About

PCA is a linear dimensionality reduction algorithm that projects high-dimensional data into a lower-dimensional space while preserving as much variance (information) as possible.

This project implements PCA **entirely from scratch** using only NumPy, then applies it to the classic **Iris dataset** (4D → 2D / 3D) with rich visualizations.

---

## 🧮 Algorithm Steps

| # | Step | Formula |
|---|------|---------|
| 1️⃣ | Mean Centering | `X_centered = X - mean(X)` |
| 2️⃣ | Covariance Matrix | `Σ = (1/n-1) * X_centered.T @ X_centered` |
| 3️⃣ | Eigenvalues & Eigenvectors | `Σ · v = λ · v` |
| 4️⃣ | Sort by Eigenvalue | `λ1 > λ2 > λ3 > ...` |
| 5️⃣ | Project Data | `X_pca = X_centered @ W_k` |
| 6️⃣ | Reconstruct | `X_recon = X_pca @ W_k.T + mean` |

---

## 📁 Project Structure

```
pca-from-scratch/
├── models/
│   ├── __init__.py
│   └── pca.py              ← PCA class (fit, transform, inverse_transform)
├── utils/
│   ├── __init__.py
│   ├── data_loader.py      ← Dataset loaders (Iris, Wine, Cancer, Digits)
│   └── helpers.py          ← Standardization & statistics utilities
├── visualization/
│   ├── __init__.py
│   └── visualize.py        ← All plotting functions
├── plots/                  ← Saved output plots (PNG)
├── main.py                 ← Entry point
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/BehruzMaxmudov1203/pca-from-scratch.git
cd pca-from-scratch
```

### 2. Create a virtual environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the project
```bash
python main.py
```

All output plots will be automatically saved to the `plots/` folder.

---

## 📊 Results & Visualizations

### 1. 🔵 2D PCA Projection

The 4-dimensional Iris data projected into 2D. The three flower classes are clearly separable.

![PCA 2D Projection](plots/pca_2d_projection.png)

---

### 2. 📈 Explained Variance

With just **2 principal components**, we retain **95.81%** of the total variance.

![Explained Variance](plots/explained_variance.png)

---

### 3. 🏆 Feature Importance

Shows how much each original feature contributes to the principal components.

![Feature Importance](plots/feature_importance.png)

---

### 4. 🔄 Original vs Reconstructed

Comparison of the original data with data reconstructed from the 2D PCA space (**MSE ≈ 0.042**).

![Original vs Reconstructed](plots/original_vs_reconstructed.png)

---

### 5. 🌐 3D PCA Projection

Three-dimensional view of the projected data, retaining **99.48%** of total variance.

![PCA 3D Projection](plots/pca_3d_projection.png)

---

### 6. 🔥 PCA Components Heatmap

Heatmap of the loading matrix — shows the weight of each feature in each principal component.

![Components Heatmap](plots/components_heatmap.png)

---

## 📝 Summary of Results

| Model | Reduction | Variance Retained | MSE |
|-------|-----------|-------------------|-----|
| PCA 2D | 4D → 2D | **95.81%** | 0.0419 |
| PCA 3D | 4D → 3D | **99.48%** | — |
| PCA 4D | 4D → 4D | **100.00%** | 0.0 |

**Top features by importance (2D PCA):**
| Feature | Importance |
|---------|-----------|
| `sepal width (cm)` | 35.84% |
| `sepal length (cm)` | 27.00% |
| `petal width (cm)` | 18.99% |
| `petal length (cm)` | 18.18% |

---

## 🛠️ Tech Stack

| Library | Version | Purpose |
|---------|---------|---------|
| `numpy` | ≥ 1.20 | Core PCA computations |
| `matplotlib` | ≥ 3.4 | Visualization |
| `scikit-learn` | ≥ 1.0 | Dataset loading only |

---

## 👤 Author

**Behruz Maxmudov**
- GitHub: [@BehruzMaxmudov1203](https://github.com/BehruzMaxmudov1203)
