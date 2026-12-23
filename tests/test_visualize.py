import matplotlib.pyplot as plt
import numpy as np

from models.pca import PCA
from visualization import visualize


def test_components_heatmap_shows_components_as_rows(monkeypatch):
    X = np.random.default_rng(0).normal(size=(30, 4))
    pca = PCA(n_components=2).fit(X)
    names = ["f1", "f2", "f3", "f4"]
    captured = {}
    monkeypatch.setattr(plt, "close", lambda *a, **k: captured.setdefault("fig", plt.gcf()))
    visualize.plot_components_heatmap(pca, names, show_plot=False)
    ax = captured["fig"].axes[0]
    image = ax.get_images()[0].get_array()
    assert image.shape == (2, 4)
    np.testing.assert_allclose(image, pca.components_)
    assert [t.get_text() for t in ax.get_xticklabels()] == names
    assert [t.get_text() for t in ax.get_yticklabels()] == ["PC1", "PC2"]
    monkeypatch.undo()
    plt.close("all")
