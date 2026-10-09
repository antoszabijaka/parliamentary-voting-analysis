import json

import pytest

from analysis import calculate_adjusted_rand_index, calculate_agreement_index, calculate_rae_index
from utils import save_metrics


def test_calculate_adjusted_rand_index_matches_known_partition():
    result = calculate_adjusted_rand_index(
        [0, 0, 1, 1], ["a", "b", "c", "d"], {"a": "A", "b": "A", "c": "B", "d": "B"}
    )

    assert result == 1.0


def test_calculate_agreement_index_handles_unanimity_and_split_vote():
    result = calculate_agreement_index(
        [[1, 1], [1, -1], [-1, -1]],
        ["a", "b", "c"],
        {"a": "A", "b": "A", "c": "A"},
    )

    assert result["by_group"]["A"] == pytest.approx(0.5)
    assert result["mean"] == pytest.approx(0.5)


def test_calculate_rae_index_for_each_group():
    labels = [0, 1, 0, 0, 1]
    names = ["a", "b", "c", "d", "e"]
    groups = {"a": "A", "b": "A", "c": "B", "d": "B", "e": "B"}

    result = calculate_rae_index(labels, names, groups)

    assert result["A"] == pytest.approx(0.5)
    assert result["B"] == pytest.approx(4 / 9)


def test_calculate_rae_index_is_zero_for_homogeneous_group():
    result = calculate_rae_index([1, 1], ["a", "b"], {"a": "A", "b": "A"})

    assert result == {"A": 0.0}


def test_calculate_rae_index_rejects_mismatched_inputs():
    with pytest.raises(ValueError, match="same length"):
        calculate_rae_index([0], ["a", "b"], {"a": "A", "b": "A"})


def test_save_metrics_writes_rae_and_agreement_to_json(tmp_path):
    out_path = tmp_path / "cluster_results.csv"
    metrics = {
        "rae_index": 0.25,
        "agreement_index": 0.75,
        "rae_index_by_group": {"A": 0.2, "B": 0.3},
        "agreement_index_by_group": {"A": 0.7, "B": 0.8},
    }

    save_metrics(metrics, str(out_path))

    exported_path = tmp_path / "cluster_results_metrics.json"
    assert exported_path.exists()
    with exported_path.open("r", encoding="utf-8") as fh:
        saved = json.load(fh)

    assert saved["rae_index"] == pytest.approx(0.25)
    assert saved["agreement_index"] == pytest.approx(0.75)
    assert saved["rae_index_by_group"]["A"] == pytest.approx(0.2)
    assert saved["agreement_index_by_group"]["B"] == pytest.approx(0.8)