"""End-to-end smoke tests of main.py."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import main

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_PLOTS = {"pca_2d_projection.png", "explained_variance.png", "feature_importance.png",
                  "original_vs_reconstructed.png", "pca_3d_projection.png",
                  "components_heatmap.png"}


def test_main_writes_metrics_and_plots(tmp_path, capsys):
    metrics_file = tmp_path / "reports" / "metrics.json"
    plots_dir = tmp_path / "plots"
    pca_2d, X_pca_2d, pca_3d, X_pca_3d = main.main(
        ["--plots-dir", str(plots_dir), "--metrics-file", str(metrics_file)])

    assert X_pca_2d.shape == (150, 2) and X_pca_3d.shape == (150, 3)
    assert EXPECTED_PLOTS == {p.name for p in plots_dir.iterdir()}

    report = json.loads(metrics_file.read_text())
    ratios = report["explained_variance_ratio"]
    assert len(ratios) == 4 and sum(ratios) == pytest.approx(1.0, abs=1e-5)
    assert report["components"]["2"]["cumulative_explained_variance_ratio"] == pytest.approx(
        float(np.sum(pca_2d.explained_variance_ratio_)), abs=1e-6)
    assert report["components"]["4"]["reconstruction_mse"] == pytest.approx(0.0, abs=1e-9)
    for scores in report["feature_importance_2d"].values():
        assert sum(scores.values()) == pytest.approx(1.0, abs=1e-5)

    # The printed summary uses the computed values (no hard-coded figures).
    out = capsys.readouterr().out
    three = report["components"]["3"]["cumulative_explained_variance_ratio"]
    assert f"Cumulative explained variance: {100 * three:.2f}%" in out


def test_main_is_reproducible(tmp_path):
    for name in ("a.json", "b.json"):
        main.main(["--no-plots", "--metrics-file", str(tmp_path / name)])
    assert (tmp_path / "a.json").read_text() == (tmp_path / "b.json").read_text()


def test_cli_entry_point(tmp_path):
    env = {**os.environ, "MPLBACKEND": "Agg"}
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "main.py"), "--no-plots",
         "--metrics-file", str(tmp_path / "metrics.json")],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=True,
    )
    assert "STEP-BY-STEP PCA" in proc.stdout
    assert (tmp_path / "metrics.json").exists()


def test_manual_pca_matches_class():
    from models.pca import PCA

    X_manual = main.manual_pca()
    X_class = PCA(n_components=1).fit_transform(np.array([[1, 2], [3, 4], [5, 6]]))
    np.testing.assert_allclose(np.abs(X_manual), np.abs(X_class), atol=1e-12)
