import csv
import importlib.util
import json
from pathlib import Path

from src.monitoring.drift import EXPECTED_COLUMNS, load_current


ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts" / "make_drift_fixtures.py"
CSV_PATH = ROOT / "data" / "splits" / "test" / "X_test.csv"


def _script():
    spec = importlib.util.spec_from_file_location("make_drift_fixtures", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(module, output, seed=42, csv_path=CSV_PATH):
    assert module.main(["--test-csv", str(csv_path), "--out-dir", str(output), "--rows", "1000", "--seed", str(seed)]) == 0


def _read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _original_rows():
    with CSV_PATH.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))[:1000]


def _coerce(row):
    result = dict(row)
    result["SeniorCitizen"] = int(result["SeniorCitizen"])
    result["tenure"] = int(result["tenure"])
    result["MonthlyCharges"] = float(result["MonthlyCharges"])
    result["TotalCharges"] = float(result["TotalCharges"])
    return result


def test_feature_columns_match_expected():
    assert _script().FEATURE_COLUMNS == list(EXPECTED_COLUMNS)


def test_files_have_expected_shape(tmp_path):
    module = _script()
    _run(module, tmp_path)
    for name in ("current_stable.jsonl", "current_drift.jsonl"):
        rows = _read(tmp_path / name)
        assert len(rows) == 1000
        assert all(len(row) == 19 and list(row) == list(EXPECTED_COLUMNS) for row in rows)
        assert all("customerID" not in row for row in rows)


def test_generation_is_deterministic_and_seeded(tmp_path):
    module = _script()
    first = tmp_path / "first"
    second = tmp_path / "second"
    third = tmp_path / "third"
    _run(module, first, 42)
    _run(module, second, 42)
    _run(module, third, 43)
    assert (first / "current_stable.jsonl").read_bytes() == (second / "current_stable.jsonl").read_bytes()
    assert (first / "current_drift.jsonl").read_bytes() == (second / "current_drift.jsonl").read_bytes()
    assert (first / "current_stable.jsonl").read_bytes() == (third / "current_stable.jsonl").read_bytes()
    assert (first / "current_drift.jsonl").read_bytes() != (third / "current_drift.jsonl").read_bytes()


def test_stable_contains_first_and_last_source_rows(tmp_path):
    module = _script()
    _run(module, tmp_path)
    stable = _read(tmp_path / "current_stable.jsonl")
    expected = [_coerce(_original_rows()[index]) for index in (0, 999)]
    assert stable[0] == {key: expected[0][key] for key in module.FEATURE_COLUMNS}
    assert stable[-1] == {key: expected[1][key] for key in module.FEATURE_COLUMNS}


def test_drift_invariants(tmp_path):
    module = _script()
    _run(module, tmp_path)
    original = [_coerce(row) for row in _original_rows()]
    stable = _read(tmp_path / "current_stable.jsonl")
    drift = _read(tmp_path / "current_drift.jsonl")
    for source, row in zip(original, drift):
        assert row["tenure"] == max(0, round(source["tenure"] / 4))
        assert row["MonthlyCharges"] <= 150
        assert row["TotalCharges"] <= 10000
        if row["tenure"] == 0:
            assert row["TotalCharges"] == 0
        if row["PhoneService"] == "No":
            assert row["MultipleLines"] == "No phone service"
    stable_share = sum(row["Contract"] == "Month-to-month" for row in stable) / len(stable)
    drift_share = sum(row["Contract"] == "Month-to-month" for row in drift) / len(drift)
    assert drift_share > stable_share


def test_rows_pass_drift_validation(tmp_path):
    module = _script()
    _run(module, tmp_path)
    for name in ("current_stable.jsonl", "current_drift.jsonl"):
        dataframe = load_current(tmp_path / name)
        assert len(dataframe) == 1000
        assert set(dataframe.columns) == set(EXPECTED_COLUMNS)
        assert "customerID" not in dataframe.columns


def test_missing_csv_returns_two(tmp_path):
    module = _script()
    missing = tmp_path / "missing.csv"
    assert module.main(["--test-csv", str(missing), "--out-dir", str(tmp_path / "out")]) == 2
