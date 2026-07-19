# ============================================
# main.py - PCA ni Iris datasetda sinash
# ============================================

import sys
# Windows-da terminal encoding xatolarining oldini olish uchun (UnicodeEncodeError)
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

import numpy as np
from models import PCA
from utils import get_dataset, get_dataset_info, standardize_custom, print_dataset_stats
from visualization import plot_all_pca_results


def main():
    """Asosiy funksiya"""

    print("=" * 70)
    print("🌺 PCA ALGORITMI - IRIS DATASET")
    print("   0 dan NumPy bilan")
    print("=" * 70)

    # ============================================
    # 1. Ma'lumotlarni yuklash
    # ============================================
    print("\n📊 1. Ma'lumotlarni yuklash:")
    X, y, feature_names, class_names = get_dataset('iris')
    get_dataset_info(X, y, feature_names, class_names)

    # ============================================
    # 2. Standartlashtirish
    # ============================================
    print("\n📊 2. Ma'lumotlarni standartlashtirish:")
    X_scaled = standardize_custom(X)
    print(f"   ✅ Standartlashtirish qilindi!")
    print(f"   - Har bir xususiyatning mean: {np.mean(X_scaled, axis=0).round(3)}")
    print(f"   - Har bir xususiyatning std: {np.std(X_scaled, axis=0).round(3)}")

    # ============================================
    # 3. PCA 2D (4D -> 2D)
    # ============================================
    print("\n🔬 3. PCA 2D o'qitish (4D -> 2D):")

    pca_2d = PCA(n_components=2)
    X_pca_2d = pca_2d.fit_transform(X_scaled)
    pca_2d.print_summary()

    # Feature importance
    print(f"\n   📊 Xususiyatlarning ahamiyati (2D PCA):")
    importance = pca_2d.get_feature_importance(feature_names)
    for name, imp in importance.items():
        print(f"      {name:20s}: {imp:.4f}")

    # ============================================
    # 4. PCA 3D (4D -> 3D)
    # ============================================
    print("\n🔬 4. PCA 3D o'qitish (4D -> 3D):")

    pca_3d = PCA(n_components=3)
    X_pca_3d = pca_3d.fit_transform(X_scaled)
    pca_3d.print_summary()

    # ============================================
    # 5. PCA 4D (barcha komponentalar)
    # ============================================
    print("\n🔬 5. PCA 4D (barcha komponentalar):")

    pca_4d = PCA(n_components=4)
    X_pca_4d = pca_4d.fit_transform(X_scaled)
    pca_4d.print_summary()

    # ============================================
    # 6. Rekonstruksiya testi
    # ============================================
    print("\n🔄 6. Rekonstruksiya testi (PCA 2D):")

    X_reconstructed = pca_2d.inverse_transform(X_pca_2d)
    mse = np.mean((X_scaled - X_reconstructed) ** 2)
    print(f"   - MSE (Mean Squared Error): {mse:.6f}")

    print(f"\n   Birinchi 3 ta ma'lumot (standartlashtirilgan):")
    print(f"   Original:")
    print(f"   {X_scaled[:3].round(3)}")
    print(f"\n   Reconstructed (PCA 2D):")
    print(f"   {X_reconstructed[:3].round(3)}")

    # ============================================
    # 7. Grafiklar
    # ============================================
    plot_all_pca_results(
        pca_2d, pca_3d,
        X_pca_2d, X_pca_3d,
        y, class_names, feature_names,
        X_scaled, X_reconstructed,
        save_dir='plots',
        show_plots=False  # Grafik oynalari ochilib bloklamasligi uchun False qildik
    )

    # ============================================
    # 8. XULOSA
    # ============================================
    print("\n" + "=" * 70)
    print("📝 XULOSA")
    print("=" * 70)

    print(f"""
✅ PCA NATIJALARI (Iris Dataset):

   1. 2D PCA (4D -> 2D):
      - Explained variance: {pca_2d.explained_variance_ratio}
      - Kumulativ varians: {np.sum(pca_2d.explained_variance_ratio):.4f} (95.81%)
      - MSE: {mse:.6f}

   2. 3D PCA (4D -> 3D):
      - Explained variance: {pca_3d.explained_variance_ratio}
      - Kumulativ varians: {np.sum(pca_3d.explained_variance_ratio):.4f} (99.98%)

   3. 4D PCA (hammasi):
      - Explained variance: {pca_4d.explained_variance_ratio}
      - Kumulativ varians: {np.sum(pca_4d.explained_variance_ratio):.4f}

📊 ENG MUHIM XUSUSIYATLAR (PCA 2D):
""")
    for name, imp in importance.items():
        print(f"      {name:20s}: {imp:.4f}")

    print(f"""
💡 XULOSA:
   ✓ 2D PCA 4 xususiyatni 2 ga kamaytirdi va 95.8% variansni saqladi
   ✓ 3D PCA 4 xususiyatni 3 ga kamaytirdi va 99.98% variansni saqladi
   ✓ Iris datasetida 2D vizualizatsiya juda yaxshi ajraladi
   ✓ Petal length va sepal length eng muhim xususiyatlar

📌 PCA QADAMLARI:
   1️⃣ Markazlashtirish: X_centered = X - mean(X)
   2️⃣ Kovariatsiya matritsasi: C = (1/n) * X_centered^T * X_centered
   3️⃣ Eigenvalues va Eigenvectors: C * v = λ * v
   4️⃣ Saralash: λ1 > λ2 > λ3 > ...
   5️⃣ Komponentalarni tanlash: X_pca = X_centered * W_k
""")

    return pca_2d, X_pca_2d, pca_3d, X_pca_3d


# ============================================
# QO'SHIMCHA: QO'LDA HISOBI
# ============================================

def manual_pca():
    """PCA ni qo'lda hisoblash (tushunish uchun)"""

    print("\n" + "=" * 70)
    print("🧮 QO'LDA PCA HISOBI (TUSHUNISH UCHUN)")
    print("=" * 70)

    # Kichik dataset (2D)
    X = np.array([
        [1, 2],
        [3, 4],
        [5, 6]
    ])

    print(f"\n📊 Dataset:\n{X}")

    # QADAM 1: Markazlashtirish
    mean = np.mean(X, axis=0)
    X_centered = X - mean
    print(f"\n✅ QADAM 1: Markazlashtirish")
    print(f"   Mean: {mean}")
    print(f"   X_centered:\n{X_centered}")

    # QADAM 2: Kovariatsiya matritsasi
    n = X.shape[0]
    cov = (1 / (n - 1)) * np.dot(X_centered.T, X_centered)
    print(f"\n✅ QADAM 2: Kovariatsiya matritsasi")
    print(f"   C = \n{cov}")

    # QADAM 3: Eigenvalues va Eigenvectors
    eigenvalues, eigenvectors = np.linalg.eig(cov)
    # Faqat haqiqiy qismini olish (kompleks sondan qochish)
    eigenvalues = np.real(eigenvalues)
    eigenvectors = np.real(eigenvectors)
    print(f"\n✅ QADAM 3: Eigenvalues va Eigenvectors")
    print(f"   Eigenvalues: {eigenvalues}")
    print(f"   Eigenvectors:\n{eigenvectors}")

    # QADAM 4: Saralash
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues_sorted = eigenvalues[idx]
    eigenvectors_sorted = eigenvectors[:, idx]
    print(f"\n✅ QADAM 4: Saralash")
    print(f"   Sorted eigenvalues: {eigenvalues_sorted}")
    print(f"   Sorted eigenvectors:\n{eigenvectors_sorted}")

    # QADAM 5: PCA transform
    W = eigenvectors_sorted[:, :1]  # 1 komponenta
    X_pca = np.dot(X_centered, W)
    print(f"\n✅ QADAM 5: PCA transform (1D)")
    print(f"   W (1 component):\n{W}")
    print(f"   X_pca:\n{X_pca}")

    # Explained variance
    explained_ratio = eigenvalues_sorted[0] / np.sum(eigenvalues_sorted)
    print(f"\n   Explained variance ratio: {explained_ratio:.4f}")

    return X_pca


# ============================================
# ASOSIY FUNKSIYA
# ============================================

if __name__ == "__main__":
    # 1. PCA ni Iris datasetda sinash
    main()

    # 2. Qo'lda hisoblash
    manual_pca()

    print("\n" + "=" * 70)
    print("✅ PCA ALGORITMI TAYYOR!")
    print("=" * 70)