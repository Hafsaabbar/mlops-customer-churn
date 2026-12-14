import hashlib
import json

import pandas as pd
import pytest

from src.monitoring.drift import (
    EXPECTED_COLUMNS,
    InputValidationError,
    _validate_columns,
    build_summary,
    compute_sha256,
    decide,
    load_current,
    run_pipeline,
)


@pytest.mark.parametrize(
    ("share", "expected"),
    [(0.20, "ANALYSER"), (0.1999, "SURVEILLER"), (0.2105, "ANALYSER"), (0.0, "SURVEILLER")],
)
def test_decide(share, expected):
    assert decide(share, 0.20) == expected


def test_validate_columns_removes_customer_id():
    data = pd.DataFrame([{column: index for index, column in enumerate(EXPECTED_COLUMNS)}])
    data["customerID"] = "client-1"
    assert list(_validate_columns(data).columns) == EXPECTED_COLUMNS


def test_validate_columns_rejects_missing_column():
    data = pd.DataFrame([{column: 1 for column in EXPECTED_COLUMNS[:-1]}])
    with pytest.raises(InputValidationError, match="TotalCharges"):
        _validate_columns(data)


def test_validate_columns_rejects_extra_column():
    data = pd.DataFrame([{column: 1 for column in EXPECTED_COLUMNS}])
    data["unexpected"] = 1
    with pytest.raises(InputValidationError, match="unexpected"):
        _validate_columns(data)


def test_load_current_reads_nested_jsonl(tmp_path):
    path = tmp_path / "nested.jsonl"
    features = {column: index for index, column in enumerate(EXPECTED_COLUMNS)}
    path.write_text(json.dumps({"features": features, "prediction": 1}) + "\n", encoding="utf-8")
    assert list(load_current(path).columns) == EXPECTED_COLUMNS


def test_load_current_reads_flat_jsonl(tmp_path):
    path = tmp_path / "flat.jsonl"
    features = {column: index for index, column in enumerate(EXPECTED_COLUMNS)}
    path.write_text(json.dumps({**features, "probability": 0.8}) + "\n", encoding="utf-8")
    assert list(load_current(path).columns) == EXPECTED_COLUMNS


def test_load_current_ignores_non_feature_csv_columns(tmp_path):
    path = tmp_path / "current.csv"
    data = {column: [index] for index, column in enumerate(EXPECTED_COLUMNS)}
    data.update({"prediction": [1], "probability": [0.8], "customerID": ["client-1"]})
    pd.DataFrame(data).to_csv(path, index=False)
    assert list(load_current(path).columns) == EXPECTED_COLUMNS


def test_build_summary_has_no_customer_identifier():
    summary = build_summary("scenario", 1, 1, [], 0.0, 0.20, "SURVEILLER", "a", "b")
    serialized = json.dumps(summary)
    assert "customerID" not in serialized
    assert "customer_id" not in serialized


def test_compute_sha256_is_stable_and_changes(tmp_path):
    path = tmp_path / "input.txt"
    path.write_text("first", encoding="utf-8")
    first = compute_sha256(path)
    assert first == compute_sha256(path)
    path.write_text("second", encoding="utf-8")
    assert first != compute_sha256(path)


def _write_valid_csv(path):
    data = {column: [index] for index, column in enumerate(EXPECTED_COLUMNS)}
    pd.DataFrame(data).to_csv(path, index=False)


def test_run_pipeline_returns_zero_below_decision_threshold(tmp_path, monkeypatch):
    reference_path = tmp_path / "reference.csv"
    current_path = tmp_path / "current.csv"
    _write_valid_csv(reference_path)
    _write_valid_csv(current_path)

    def fake_compute(*args, **kwargs):
        return 0.0526, ["tenure"], {}

    monkeypatch.setattr("src.monitoring.drift.compute_drift_report", fake_compute)
    assert run_pipeline(reference_path, current_path, tmp_path / "out", "scenario") == 0


def test_run_pipeline_returns_one_at_or_above_decision_threshold(tmp_path, monkeypatch):
    reference_path = tmp_path / "reference.csv"
    current_path = tmp_path / "current.csv"
    _write_valid_csv(reference_path)
    _write_valid_csv(current_path)

    def fake_compute(*args, **kwargs):
        return 0.2105, EXPECTED_COLUMNS[:4], {}

    monkeypatch.setattr("src.monitoring.drift.compute_drift_report", fake_compute)
    assert run_pipeline(reference_path, current_path, tmp_path / "out", "scenario") == 1


def test_run_pipeline_returns_two_for_missing_current_file(tmp_path):
    reference_path = tmp_path / "reference.csv"
    _write_valid_csv(reference_path)
    assert run_pipeline(reference_path, tmp_path / "missing.csv", tmp_path / "out", "scenario") == 2


def test_run_pipeline_returns_three_for_internal_error(tmp_path, monkeypatch):
    reference_path = tmp_path / "reference.csv"
    current_path = tmp_path / "current.csv"
    _write_valid_csv(reference_path)
    _write_valid_csv(current_path)

    def fake_compute(*args, **kwargs):
        raise RuntimeError("report failure")

    monkeypatch.setattr("src.monitoring.drift.compute_drift_report", fake_compute)
    assert run_pipeline(reference_path, current_path, tmp_path / "out", "scenario") == 3
