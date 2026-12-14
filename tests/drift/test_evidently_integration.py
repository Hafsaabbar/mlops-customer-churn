import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("evidently")

from src.monitoring.drift import compute_drift_report, load_reference


ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts" / "make_drift_fixtures.py"
REFERENCE_PATH = ROOT / "data" / "splits" / "train" / "X_train.csv"


def _fixture_script():
    spec = importlib.util.spec_from_file_location("make_drift_fixtures", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_real_evidently_reports_for_stable_and_drifted_inputs(tmp_path):
    fixture_dir = tmp_path / "inputs"
    assert _fixture_script().main(["--out-dir", str(fixture_dir)]) == 0
    reference = load_reference(REFERENCE_PATH)

    stable_html = tmp_path / "stable.html"
    stable_share, stable_columns, _ = compute_drift_report(
        reference,
        load_reference(fixture_dir / "current_stable.jsonl"),
        0.20,
        stable_html,
    )
    assert stable_share == 0.0
    assert stable_columns == []
    assert stable_html.is_file() and stable_html.stat().st_size > 0

    drift_html = tmp_path / "drift.html"
    drift_share, drift_columns, _ = compute_drift_report(
        reference,
        load_reference(fixture_dir / "current_drift.jsonl"),
        0.20,
        drift_html,
    )
    assert drift_share == pytest.approx(4 / 19)
    assert set(drift_columns) == {"Contract", "tenure", "MonthlyCharges", "TotalCharges"}
    assert drift_html.is_file() and drift_html.stat().st_size > 0
