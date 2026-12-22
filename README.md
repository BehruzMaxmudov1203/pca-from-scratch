# PCA From Scratch with NumPy

Principal Component Analysis implemented with NumPy only (scikit-learn is used to load the data and,
in the tests, as a reference) and applied to the Iris dataset: two principal components keep
**95.81%** of the variance of the four standardised features.

All numbers below are read from [`reports/metrics.json`](reports/metrics.json), which
`python main.py` writes.

## Results

Iris, 150 samples, 4 features standardised to zero mean and unit variance:

| Components kept | Variance explained (cumulative) | Reconstruction MSE |
| :--- | :---: | :---: |
| 2 (4D → 2D) | 95.81% | 0.041868 |
| 3 (4D → 3D) | 99.48% | 0.005179 |
| 4 (all) | 100.00% | 0.000000 |

Explained variance ratio per component: PC1 0.7296, PC2 0.2285, PC3 0.0367, PC4 0.0052
(`explained_variance_ratio`, `components.<k>` in `reports/metrics.json`).

### 2D projection

Setosa is separated from the other two species along PC1; versicolor and virginica overlap partly.

![PCA 2D projection](plots/pca_2d_projection.png)

### Explained variance

![Explained variance](plots/explained_variance.png)

### Loadings

Each row is a principal axis. PC1 weights sepal length, petal length and petal width positively and
sepal width negatively; PC2 is dominated by sepal width (loading 0.92). Axis signs are arbitrary in
PCA; here the largest-magnitude loading of each axis is made positive.

![Components heatmap](plots/components_heatmap.png)

### Feature importance (2 components)

Two scores are reported (`feature_importance_2d` in `reports/metrics.json`); both sum to 1:

| Feature | Sum of absolute loadings | Share of retained variance |
| :--- | :---: | :---: |
| sepal length (cm) | 0.2700 | 0.2407 |
| sepal width (cm) | 0.3584 | 0.2586 |
| petal length (cm) | 0.1818 | 0.2567 |
| petal width (cm) | 0.1899 | 0.2440 |

- *Sum of absolute loadings* (the original score of this project) adds `|loading|` over PC1 and PC2
  and counts both components equally, although PC1 explains about three times as much variance as
  PC2. Sepal width ranks first because it dominates PC2.
- *Share of retained variance* weights each squared loading by the component's explained variance
  ratio. By this measure all four standardised features contribute almost equally to the 2D
  projection.

![Feature importance](plots/feature_importance.png)

### Reconstruction and 3D projection

Original standardised values of the first five samples and their reconstructions from two
components:

![Original vs reconstructed](plots/original_vs_reconstructed.png)

![PCA 3D projection](plots/pca_3d_projection.png)

## Quick start

```bash
git clone https://github.com/BehruzMaxmudov1203/pca-from-scratch.git
cd pca-from-scratch
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py                     # writes reports/metrics.json and the plots in plots/
```

Options: `--plots-dir DIR`, `--metrics-file PATH`, `--no-plots`. Python 3.11 or 3.12 is recommended
(the CI matrix); the code uses features from Python 3.10.

Run the tests and the linter:

```bash
pip install -r requirements-dev.txt
pytest --cov
ruff check .
```

## How it works

`models/pca.py` computes PCA from the singular value decomposition of the mean-centred data:

| Step | Operation |
| :--- | :--- |
| 1. Centre | `X_c = X - mean(X)` |
| 2. Decompose | `X_c = U S Vᵀ` (`np.linalg.svd`, economy size) |
| 3. Axes | rows of `Vᵀ`, i.e. the eigenvectors of the covariance matrix `C = X_cᵀ X_c / (n − 1)`; the sign of each axis is fixed so that its largest-magnitude loading is positive |
| 4. Variances | `S² / (n − 1)`, i.e. the eigenvalues of `C`, already in descending order |
| 5. Project | `X_pca = X_c W_k`, where `W_k` holds the first k axes |
| 6. Reconstruct | `X_rec = X_pca W_kᵀ + mean(X)` |

The SVD gives the same axes and variances as an eigendecomposition of the covariance matrix, without
forming that matrix. It returns real, orthonormal axes even when the data are rank-deficient; the
previous version used `np.linalg.eig`, a solver for general (non-symmetric) matrices, which returned
non-orthogonal axes when an eigenvalue was repeated (for example Iris with two duplicated columns).
`main.py` also prints a step-by-step eigendecomposition of a 2 × 2 covariance matrix
(`np.linalg.eigh`) for illustration.

The class keeps the attributes of earlier versions (`components` with shape
`(n_features, n_components)`, `explained_variance`, `explained_variance_ratio`, `mean`) and adds
scikit-learn-style ones (`components_`, `explained_variance_`, `explained_variance_ratio_`,
`singular_values_`, `mean_`). Invalid parameters or inputs raise `ValueError`; methods that need a
fitted model raise `RuntimeError` before `fit`.

### Verification

The test suite (`tests/`) checks against `sklearn.decomposition.PCA` on Iris (raw and standardised),
Wine, Breast Cancer and Digits:

- explained variance ratios agree to 1e-10, and explained variances and singular values to a
  relative 1e-10;
- components and projections agree up to the sign of each axis, and reconstructions agree;
- with duplicated columns the axes stay orthonormal (`W Wᵀ = I` to 1e-10);
- the sign convention is deterministic (refitting, or fitting on shuffled rows, gives the same axes);
- invalid inputs are rejected, and `main.py` runs end to end and writes identical metrics files on
  repeated runs.

## Project structure

```text
pca-from-scratch/
├── models/
│   └── pca.py              # PCA class (fit, transform, inverse_transform)
├── utils/
│   ├── data_loader.py      # scikit-learn dataset loaders
│   └── helpers.py          # standardisation
├── visualization/
│   └── visualize.py        # plotting functions
├── plots/                  # plots written by main.py
├── reports/metrics.json    # numbers written by main.py
├── tests/                  # pytest suite
├── main.py                 # command-line entry point
├── requirements.txt        # runtime dependencies
└── requirements-dev.txt    # test and lint tools
```

## Limitations

- Standardisation uses all 150 samples. That is appropriate for this descriptive analysis; if PCA
  were used as a preprocessing step for a model, the scaler and PCA would have to be fitted on the
  training data only.
- Loadings-based importance scores describe the projection, not predictive importance for the
  species label.
- The decomposition is a full SVD in memory, which suits small and medium datasets.

## Data

The Iris dataset is loaded at run time from the copy bundled with scikit-learn; it is not stored in
this repository. Source: Fisher, R. (1936). Iris [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C56C76. UCI distributes it under the
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) licence.

## Authorship and AI assistance

Author: **Behruz Maxmudov** ([@BehruzMaxmudov1203](https://github.com/BehruzMaxmudov1203)).

The December 2026 revision (SVD-based computation, input validation, corrected console summary and
components heatmap, tests, CI and this README) was implemented with an AI coding assistant (Claude);
the commits carry a `Co-Authored-By` trailer.
