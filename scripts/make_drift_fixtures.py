"""Create stable and drifted JSONL inputs for the drift report."""

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path


FEATURE_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]


def _coerce_row(row):
    """Coerce the same fields as traffic_generator._coerce_row."""
    result = dict(row)
    result["SeniorCitizen"] = int(result["SeniorCitizen"])
    result["tenure"] = int(result["tenure"])
    result["MonthlyCharges"] = float(result["MonthlyCharges"])
    result["TotalCharges"] = float(result["TotalCharges"])
    return result


def _read_rows(csv_path, row_count):
    if not csv_path.is_file():
        raise ValueError("test CSV is absent")
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("test CSV is empty")
        missing = [column for column in FEATURE_COLUMNS if column not in reader.fieldnames]
        if "customerID" not in reader.fieldnames:
            missing.append("customerID")
        if missing:
            raise ValueError("test CSV has missing columns")
        rows = []
        for row in reader:
            rows.append(_coerce_row(row))
            if len(rows) == row_count:
                break
    if len(rows) < row_count:
        raise ValueError("test CSV has fewer rows than requested")
    return rows


def _drift_row(row, rng):
    """Keep this transformation identical to run_drift in traffic_generator.py."""
    result = dict(row)
    if rng.random() < 0.9:
        result["Contract"] = "Month-to-month"
    new_tenure = max(0, round(result["tenure"] / 4))
    new_monthly = min(150.0, result["MonthlyCharges"] * 1.4)
    result["tenure"] = new_tenure
    result["MonthlyCharges"] = round(new_monthly, 2)
    result["TotalCharges"] = (
        0.0 if new_tenure == 0 else min(10000.0, round(new_tenure * new_monthly, 2))
    )
    if result["PhoneService"] == "No":
        result["MultipleLines"] = "No phone service"
    return result


def _write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            ordered = {column: row[column] for column in FEATURE_COLUMNS}
            json.dump(ordered, handle, ensure_ascii=True, separators=(",", ":"))
            handle.write("\n")


def _report(path, rows):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    share = sum(row["Contract"] == "Month-to-month" for row in rows) / len(rows)
    print(f"{path}: {len(rows)} lines, SHA-256 {digest}, Contract=Month-to-month share {share}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-csv", default="data/splits/test/X_test.csv")
    parser.add_argument("--out-dir", default="reports/drift/inputs")
    parser.add_argument("--rows", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.rows < 0:
        print("--rows must be non-negative", file=sys.stderr)
        return 2
    try:
        source = _read_rows(Path(args.test_csv), args.rows)
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(str(error), file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stable_path = out_dir / "current_stable.jsonl"
    drift_path = out_dir / "current_drift.jsonl"
    stable = [{column: row[column] for column in FEATURE_COLUMNS} for row in source]
    drift_rng = random.Random(args.seed)
    drift = [_drift_row(row, drift_rng) for row in source]
    _write_jsonl(stable_path, stable)
    _write_jsonl(drift_path, drift)
    _report(stable_path, stable)
    _report(drift_path, drift)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
