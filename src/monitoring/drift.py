"""Customer churn input validation and drift monitoring helpers."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


EXPECTED_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

NON_FEATURE_COLUMNS = ("customerID", "customer_id", "prediction", "probability")


class InputValidationError(Exception):
    """Raised when monitoring input does not match the expected schema."""


def compute_sha256(path: str | Path) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of a file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove optional identifiers and validate the exact feature schema."""

    result = df.drop(columns=list(NON_FEATURE_COLUMNS), errors="ignore")
    actual = list(result.columns)
    missing = [column for column in EXPECTED_COLUMNS if column not in actual]
    extra = [column for column in actual if column not in EXPECTED_COLUMNS]
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing columns: {missing}")
        if extra:
            details.append(f"extra columns: {extra}")
        raise InputValidationError("Invalid columns; " + "; ".join(details))
    return result.loc[:, EXPECTED_COLUMNS]


def _read_jsonl(path: str | Path, current: bool) -> tuple[pd.DataFrame, dict[str, list[Any]]]:
    rows: list[dict[str, Any]] = []
    predictions: dict[str, list[Any]] = {"prediction": [], "probability": []}
    with Path(path).open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise InputValidationError(f"Invalid JSONL at line {line_number}") from error
            if not isinstance(item, dict):
                raise InputValidationError(f"JSONL line {line_number} is not an object")
            features = item.get("features") if current and "features" in item else item
            if not isinstance(features, dict):
                raise InputValidationError(f"JSONL line {line_number} has invalid features")
            rows.append(features)
            if current:
                for key in predictions:
                    if key in item:
                        predictions[key].append(item[key])
    return pd.DataFrame(rows), predictions


def _read_input(path: str | Path, current: bool) -> tuple[pd.DataFrame, dict[str, list[Any]]]:
    input_path = Path(path)
    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(input_path), {"prediction": [], "probability": []}
    if suffix in {".jsonl", ".ndjson", ".json"}:
        return _read_jsonl(input_path, current)
    raise InputValidationError("Unsupported input format; use CSV or JSONL")


def load_reference(path: str | Path) -> pd.DataFrame:
    """Load and validate a reference CSV or JSONL file."""

    data, _ = _read_input(path, current=False)
    return _validate_columns(data)


def load_current(path: str | Path) -> pd.DataFrame:
    """Load and validate current CSV or JSONL feature rows."""

    data, _ = _read_input(path, current=True)
    return _validate_columns(data)


def decide(share: float, threshold: float) -> str:
    """Return ANALYSER when the drift share reaches the threshold."""

    return "ANALYSER" if share >= threshold else "SURVEILLER"


def build_summary(
    name: str,
    reference_rows: int,
    current_rows: int,
    drifted_columns: list[str],
    drift_share: float,
    threshold: float,
    decision: str,
    reference_sha256: str,
    current_sha256: str,
) -> dict[str, Any]:
    """Build a JSON-serialisable summary without customer identifiers."""

    return {
        "scenario": name,
        "reference_rows": reference_rows,
        "current_rows": current_rows,
        "drift_share": drift_share,
        "drifted_column_count": len(drifted_columns),
        "drifted_columns": list(drifted_columns),
        "threshold_share": threshold,
        "decision": decision,
        "reference_sha256": reference_sha256,
        "current_sha256": current_sha256,
    }


def _import_evidently() -> tuple[Any, Any]:
    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report
    except ImportError:
        from evidently.legacy.metric_preset import DataDriftPreset
        from evidently.legacy.report import Report
    return Report, DataDriftPreset


def _snapshot_dict(snapshot: Any, report: Any) -> dict[str, Any]:
    for candidate in (snapshot, report):
        if isinstance(candidate, dict):
            return candidate
        as_dict = getattr(candidate, "as_dict", None)
        if callable(as_dict):
            value = as_dict()
            if isinstance(value, dict):
                return value
    raise RuntimeError("Evidently result cannot be converted to a dictionary")


def _extract_drift(snapshot_data: dict[str, Any]) -> tuple[float, list[str], dict[str, float]]:
    metrics = snapshot_data.get("metrics", [])
    drift_share: float | None = None
    drifted: list[str] = []
    scores: dict[str, float] = {}
    for metric in metrics:
        value = metric.get("value", {}) if isinstance(metric, dict) else {}
        if not isinstance(value, dict):
            continue
        if "share_of_drifted_columns" in value:
            drift_share = float(value["share_of_drifted_columns"])
        if "drifted_columns" in value and isinstance(value["drifted_columns"], list):
            drifted = [str(column) for column in value["drifted_columns"]]
        for column in value.get("column_data", []) if isinstance(value.get("column_data", []), list) else []:
            if isinstance(column, dict) and "column_name" in column:
                scores[str(column["column_name"])] = float(column.get("drift_score", 0.0))
    if drift_share is None:
        raise RuntimeError("Evidently result has no drift share")
    if not drifted and scores:
        drifted = [column for column, score in scores.items() if score >= 0.5]
    return drift_share, drifted, scores


def compute_drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    threshold: float,
    html_path: str | Path,
) -> tuple[float, list[str], dict[str, float]]:
    """Run Evidently lazily, save HTML, and return share, columns, and scores."""

    Report, DataDriftPreset = _import_evidently()
    report = Report(metrics=[DataDriftPreset(drift_share=threshold)])
    snapshot = report.run(reference_data=reference, current_data=current)
    save_html = getattr(report, "save_html", None)
    if not callable(save_html):
        save_html = getattr(snapshot, "save_html", None)
    if not callable(save_html):
        raise RuntimeError("Evidently result cannot save HTML")
    save_html(str(html_path))
    drift_share, drifted, scores = _extract_drift(_snapshot_dict(snapshot, report))
    expected_share = len(drifted) / len(EXPECTED_COLUMNS)
    if abs(drift_share - expected_share) > 1e-9:
        raise RuntimeError("Evidently drift share is inconsistent with drifted columns")
    return drift_share, drifted, scores


def run_pipeline(
    reference_path: str | Path,
    current_path: str | Path,
    out_dir: str | Path,
    name: str,
    threshold: float = 0.20,
) -> int:
    """Run monitoring: 0 no drift, 1 drift, 2 input error, 3 internal error."""

    try:
        reference = load_reference(reference_path)
        current = load_current(current_path)
        output_dir = Path(out_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        html_path = output_dir / f"{name}.html"
        drift_share, drifted, _ = compute_drift_report(reference, current, threshold, html_path)
        summary = build_summary(
            name,
            len(reference),
            len(current),
            drifted,
            drift_share,
            threshold,
            decide(drift_share, threshold),
            compute_sha256(reference_path),
            compute_sha256(current_path),
        )
        with (output_dir / f"{name}.json").open("w", encoding="utf-8") as file:
            json.dump(summary, file, indent=2)
        return 1 if decide(drift_share, threshold) == "ANALYSER" else 0
    except (
        InputValidationError,
        FileNotFoundError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError,
    ):
        print("Input error", file=sys.stderr)
        return 2
    except Exception:
        print("Internal error", file=sys.stderr)
        return 3


def _main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True)
    parser.add_argument("--current", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--threshold-share", type=float, default=0.20)
    args = parser.parse_args()
    return run_pipeline(args.reference, args.current, args.out_dir, args.name, args.threshold_share)


if __name__ == "__main__":
    raise SystemExit(_main())
