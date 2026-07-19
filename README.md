# 🌺 PCA From Scratch — NumPy bilan

> **Principal Component Analysis** algoritmi faqat NumPy kutubxonasi yordamida, 0 dan boshlab yozilgan. Iris dataset ustida sinab ko'rilgan va to'liq vizualizatsiya amalga oshirilgan.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![NumPy](https://img.shields.io/badge/NumPy-only-orange?logo=numpy)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📖 Loyiha Haqida

PCA — bu yuqori o'lchamli ma'lumotlar fazosini ularning tarkibidagi eng muhim ma'lumotlarni (variansni) saqlagan holda pastroq o'lchamli fazoga o'tkazish uchun ishlatiladigan chiziqli algoritm.

Bu loyihada **Iris dataset** (4 o'lchamli) ma'lumotlari 2D va 3D fazolarga o'tkazilgan va vizualizatsiya qilingan.

---

## 🧮 PCA Algoritmi Qadamlari

| # | Qadam | Formula |
|---|-------|---------|
| 1️⃣ | Markazlashtirish | `X_centered = X - mean(X)` |
| 2️⃣ | Kovariatsiya matritsasi | `Σ = (1/n-1) * X_centered.T @ X_centered` |
| 3️⃣ | Eigenvalues & Eigenvectors | `Σ · v = λ · v` |
| 4️⃣ | Saralash (kattadan kichikka) | `λ1 > λ2 > λ3 > ...` |
| 5️⃣ | Komponentalarni tanlash | `X_pca = X_centered @ W_k` |
| 6️⃣ | Rekonstruksiya | `X_recon = X_pca @ W_k.T + mean` |

---

## 📁 Loyiha Tuzilishi

```
pca-from-scratch/
├── models/
│   ├── __init__.py
│   └── pca.py              ← PCA klassi (fit, transform, inverse_transform)
├── utils/
│   ├── __init__.py
│   ├── data_loader.py      ← Dataset yuklash (Iris, Wine, Cancer, Digits)
│   └── helpers.py          ← Standartlashtirish va statistika
├── visualization/
│   ├── __init__.py
│   └── visualize.py        ← Barcha grafiklar
├── plots/                  ← Saqlangan grafiklar (PNG)
├── main.py                 ← Asosiy fayl
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 O'rnatish va Ishga Tushirish

### 1. Repozitoriyni klonlash
```bash
git clone https://github.com/BehruzMaxmudov1203/pca-from-scratch.git
cd pca-from-scratch
```

### 2. Virtual muhit yaratish
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Kutubxonalarni o'rnatish
```bash
pip install -r requirements.txt
```

### 4. Dasturni ishga tushirish
```bash
python main.py
```

---

## 📊 Natijalar

### 1. 🔵 PCA 2D Proyeksiyalash

Iris guli ma'lumotlari 4 o'lchamdan 2 o'lchamga keltirilganda 3 klass bir-biridan yaqqol ajralib turadi.

![PCA 2D Projection](plots/pca_2d_projection.png)

---

### 2. 📈 Tushuntirilgan Varians (Explained Variance)

Birinchi 2 ta komponent bilan **95.81%** ma'lumot variansini saqlab qolamiz.

![Explained Variance](plots/explained_variance.png)

---

### 3. 🏆 Xususiyatlar Ahamiyati (Feature Importance)

Qaysi xususiyat PCA komponentalarini hosil qilishda eng muhim ekanligini ko'rsatadi.

![Feature Importance](plots/feature_importance.png)

---

### 4. 🔄 Original vs Rekonstruksiya

2D PCA fazosidan qayta tiklangan ma'lumotlar bilan original ma'lumotlar solishtirmasi (**MSE ≈ 0.042**).

![Original vs Reconstructed](plots/original_vs_reconstructed.png)

---

### 5. 🌐 PCA 3D Proyeksiyalash

Uch o'lchamli fazoda ma'lumotlarning tasviri — **99.48%** varians saqlanadi.

![PCA 3D Projection](plots/pca_3d_projection.png)

---

### 6. 🔥 PCA Komponentalari Heatmap

Har bir xususiyatning har bir asosiy komponentadagi og'irligi (weights matritsasi).

![Components Heatmap](plots/components_heatmap.png)

---

## 📝 Natijalar Xulosasi

| Model | Komponentalar | Saqlanган Varians | MSE |
|-------|--------------|------------------|-----|
| PCA 2D | 4D → 2D | **95.81%** | 0.0419 |
| PCA 3D | 4D → 3D | **99.48%** | — |
| PCA 4D | 4D → 4D | **100%** | 0.0 |

**Eng muhim xususiyatlar (PCA 2D asosida):**
- `sepal width (cm)` — 35.84%
- `sepal length (cm)` — 27.00%
- `petal width (cm)` — 18.99%
- `petal length (cm)` — 18.18%

---

## 🛠️ Foydalanilgan Texnologiyalar

| Kutubxona | Versiya | Maqsad |
|-----------|---------|--------|
| `numpy` | ≥ 1.20 | PCA hisob-kitoblari |
| `matplotlib` | ≥ 3.4 | Vizualizatsiya |
| `scikit-learn` | ≥ 1.0 | Faqat dataset yuklash uchun |

---

## 👤 Muallif

**Behruz Maxmudov**
- GitHub: [@BehruzMaxmudov1203](https://github.com/BehruzMaxmudov1203)
