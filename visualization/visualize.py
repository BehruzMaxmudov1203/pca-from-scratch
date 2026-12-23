# ============================================
# visualize.py - Plots and visualisation
# ============================================

import matplotlib.pyplot as plt
import numpy as np


def plot_pca_2d(X_pca, y, class_names, title='PCA 2D Projection', save_path=None, show_plot=True):
    """PCA 2D scatter plot"""
    plt.figure(figsize=(10, 8))

    colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'gray']
    markers = ['o', 's', '^', 'D', 'v', '*', 'x', '+']

    unique_classes = np.unique(y)
    for i, cls in enumerate(unique_classes):
        mask = (y == cls)
        label = class_names[i] if i < len(class_names) else f'Class {cls}'
        plt.scatter(X_pca[mask, 0], X_pca[mask, 1],
                    c=colors[i % len(colors)],
                    label=label,
                    alpha=0.7, s=50,
                    marker=markers[i % len(markers)])

    plt.xlabel('Principal Component 1', fontsize=12)
    plt.ylabel('Principal Component 2', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    if show_plot:
        plt.show()
    else:
        plt.close()


def plot_pca_3d(X_pca, y, class_names, title='PCA 3D Projection', save_path=None, show_plot=True):
    """PCA 3D scatter plot"""
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'gray']

    unique_classes = np.unique(y)
    for i, cls in enumerate(unique_classes):
        mask = (y == cls)
        label = class_names[i] if i < len(class_names) else f'Class {cls}'
        ax.scatter(X_pca[mask, 0],
                   X_pca[mask, 1],
                   X_pca[mask, 2],
                   c=colors[i % len(colors)],
                   label=label,
                   alpha=0.7, s=50)

    ax.set_xlabel('PC1', fontsize=12)
    ax.set_ylabel('PC2', fontsize=12)
    ax.set_zlabel('PC3', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=10)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    if show_plot:
        plt.show()
    else:
        plt.close()


def plot_explained_variance(pca, title='Explained Variance', save_path=None, show_plot=True):
    """Explained variance per component and cumulative explained variance."""
    plt.figure(figsize=(10, 6))

    n_components = len(pca.explained_variance_ratio)

    # Bar plot
    plt.bar(range(1, n_components + 1),
            pca.explained_variance_ratio,
            alpha=0.7, color='steelblue', label='Individual')

    # Cumulative plot
    cumsum = pca.get_cumulative_variance()
    plt.plot(range(1, n_components + 1),
             cumsum, 'ro-', linewidth=2,
             label='Cumulative', markersize=8)

    # 95% threshold line
    plt.axhline(y=0.95, color='green', linestyle='--',
                alpha=0.5, label='95% threshold')

    plt.xlabel('Principal Component', fontsize=12)
    plt.ylabel('Explained Variance Ratio', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    if show_plot:
        plt.show()
    else:
        plt.close()


def plot_feature_importance(importance, feature_names, title='Feature Importance', save_path=None,
                            show_plot=True):
    """Bar chart of feature importance scores."""
    plt.figure(figsize=(10, 6))

    names = list(importance.keys())
    values = list(importance.values())

    plt.bar(names, values, color='steelblue', alpha=0.7)
    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.xlabel('Feature', fontsize=12)
    plt.ylabel('Importance', fontsize=12)
    plt.title(title, fontsize=14)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    if show_plot:
        plt.show()
    else:
        plt.close()


def plot_original_vs_reconstructed(X_original, X_reconstructed,
                                   title='Original vs Reconstructed', n_samples=5, save_path=None,
                                   show_plot=True):
    """Compare original samples with their reconstructions."""
    plt.figure(figsize=(12, 4))

    for i in range(min(n_samples, len(X_original))):
        # Original
        plt.subplot(2, n_samples, i + 1)
        if X_original.shape[1] == 64:  # Digits dataset (8x8)
            plt.imshow(X_original[i].reshape(8, 8), cmap='gray')
        else:
            plt.bar(range(X_original.shape[1]), X_original[i])
            plt.ylim([-3, 3])
        plt.title(f'Original {i + 1}')
        plt.axis('off')

        # Reconstructed
        plt.subplot(2, n_samples, n_samples + i + 1)
        if X_reconstructed.shape[1] == 64:
            plt.imshow(X_reconstructed[i].reshape(8, 8), cmap='gray')
        else:
            plt.bar(range(X_reconstructed.shape[1]), X_reconstructed[i])
            plt.ylim([-3, 3])
        plt.title(f'Reconstructed {i + 1}')
        plt.axis('off')

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    if show_plot:
        plt.show()
    else:
        plt.close()


def plot_components_heatmap(pca, feature_names, title='PCA Components Matrix', save_path=None,
                            show_plot=True):
    """Heatmap of the PCA loadings: one row per component, one column per feature."""
    loadings = pca.components_  # shape (n_components, n_features)
    plt.figure(figsize=(10, 6))

    im = plt.imshow(loadings, cmap='RdBu', aspect='auto', vmin=-1, vmax=1)
    plt.colorbar(im)

    plt.xticks(range(len(feature_names)), feature_names, rotation=45, ha='right')
    plt.yticks(range(loadings.shape[0]), [f'PC{i + 1}' for i in range(loadings.shape[0])])
    plt.title(title, fontsize=14)

    # Write the values
    for i in range(loadings.shape[0]):
        for j in range(loadings.shape[1]):
            plt.text(j, i, f'{loadings[i, j]:.2f}',
                     ha="center", va="center",
                     color="white" if abs(loadings[i, j]) > 0.5 else "black")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    if show_plot:
        plt.show()
    else:
        plt.close()


def plot_all_pca_results(pca_2d, pca_3d, X_pca_2d, X_pca_3d,
                         y, class_names, feature_names, X_scaled, X_reconstructed,
                         save_dir='plots', show_plots=True):
    """Draw and save all PCA plots."""
    import os
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    print("\nDrawing plots...")

    # 1. PCA 2D
    save_2d = os.path.join(save_dir, 'pca_2d_projection.png') if save_dir else None
    plot_pca_2d(X_pca_2d, y, class_names, 'PCA 2D - Iris Dataset', save_path=save_2d,
                show_plot=show_plots)

    # 2. Explained variance (2D)
    save_var = os.path.join(save_dir, 'explained_variance.png') if save_dir else None
    plot_explained_variance(pca_2d, 'Explained Variance (2D PCA)', save_path=save_var,
                            show_plot=show_plots)

    # 3. Feature importance
    save_imp = os.path.join(save_dir, 'feature_importance.png') if save_dir else None
    importance = pca_2d.get_feature_importance(feature_names)
    plot_feature_importance(importance, feature_names, 'Feature Importance (PCA 2D)',
                            save_path=save_imp, show_plot=show_plots)

    # 4. Original vs Reconstructed
    save_recon = os.path.join(save_dir, 'original_vs_reconstructed.png') if save_dir else None
    plot_original_vs_reconstructed(X_scaled[:5], X_reconstructed[:5],
                                   'Original vs Reconstructed (PCA 2D)', save_path=save_recon,
                                   show_plot=show_plots)

    # 5. PCA 3D
    save_3d = os.path.join(save_dir, 'pca_3d_projection.png') if save_dir else None
    plot_pca_3d(X_pca_3d, y, class_names, 'PCA 3D - Iris Dataset', save_path=save_3d,
                show_plot=show_plots)

    # 6. Components heatmap
    save_heatmap = os.path.join(save_dir, 'components_heatmap.png') if save_dir else None
    plot_components_heatmap(pca_2d, feature_names, 'PCA Components Matrix (2D)',
                            save_path=save_heatmap, show_plot=show_plots)

    if save_dir:
        print(f"Plots saved to '{save_dir}'.")
    else:
        print("Plots ready.")
