import numpy as np
from pathlib import Path

from visualization import export_dendrogram_text, export_leiden_resolution_text


def test_export_dendrogram_text(tmp_path):
    linkage_matrix = np.array([
        [0.0, 1.0, 0.2, 2],
        [2.0, 3.0, 0.5, 2],
        [4.0, 5.0, 0.9, 4],
    ])

    out_path = tmp_path / "dendrogram.txt"
    text = export_dendrogram_text(
        linkage_matrix,
        labels=["A", "B", "C", "D"],
        out_path=str(out_path),
    )

    assert "A" in text
    assert "B" in text
    assert "distance" in text.lower()
    assert out_path.exists()
    assert "A" in out_path.read_text(encoding="utf-8")


def test_export_leiden_resolution_text(tmp_path):
    labels_by_resolution = {
        0.5: np.array([0, 0, 1, 1]),
        1.0: np.array([0, 0, 1, 2]),
    }

    out_path = tmp_path / "leiden_resolutions.txt"
    text = export_leiden_resolution_text(
        labels_by_resolution,
        names=["A", "B", "C", "D"],
        groups={"A": "Group X", "B": "Group X", "C": "Group Y", "D": "Group Z"},
        out_path=str(out_path),
    )

    assert "resolution=0.5" in text
    assert "resolution=1.0" in text
    assert "Group X" in text
    assert out_path.exists()
