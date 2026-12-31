"""Measure drift detection sensitivity for selected feature scenarios."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.monitoring.drift import compute_drift_report, decide, load_reference


REFERENCE_PATH = Path("data/splits/train/X_train.csv")
OUTPUT_PATH = Path("reports/drift/sensitivity.json")
DEFAULT_THRESHOLD = 0.20


def _drift_four_columns(reference: pd.DataFrame) -> pd.DataFrame:
    result = reference.copy()
    rng = random.Random(42)
    for index in result.index:
        if rng.random() < 0.9:
            result.at[index, "Contract"] = "Month-to-month"
        tenure = max(0, round(result.at[index, "tenure"] / 4))
        monthly = min(150.0, result.at[index, "MonthlyCharges"] * 1.4)
        result.at[index, "tenure"] = tenure
        result.at[index, "MonthlyCharges"] = round(monthly, 2)
        result.at[index, "TotalCharges"] = (
            0.0 if tenure == 0 else min(10000.0, round(tenure * monthly, 2))
        )
        if result.at[index, "PhoneService"] == "No":
            result.at[index, "MultipleLines"] = "No phone service"
    return result


def _scenario_frames(reference: pd.DataFrame) -> dict[str, pd.DataFrame]:
    numeric = reference.copy()
    numeric["tenure"] = (numeric["tenure"] / 4).round().clip(lower=0).astype(int)

    categorical = reference.copy()
    categorical["Contract"] = "Month-to-month"

    two_columns = reference.copy()
    two_columns["tenure"] = (two_columns["tenure"] / 4).round().clip(lower=0).astype(int)
    two_columns["MonthlyCharges"] = (two_columns["MonthlyCharges"] * 1.4).clip(upper=150).round(2)

    return {
        "one_numeric": numeric,
        "one_categorical": categorical,
        "two_variables": two_columns,
        "four_variables": _drift_four_columns(reference),
    }


def _measure(reference: pd.DataFrame, current: pd.DataFrame, name: str) -> dict:
    html_path = Path("reports/drift") / f".sensitivity_{name}.html"
    share, columns, _ = compute_drift_report(reference, current, DEFAULT_THRESHOLD, html_path)
    two_of_nineteen = 2 / len(reference.columns)
    return {
        "scenario": name,
        "drifted_columns": columns,
        "drift_share": share,
        "decision_at_0.20": decide(share, DEFAULT_THRESHOLD),
        "decision_at_2_over_19": decide(share, two_of_nineteen),
    }


def main() -> int:
    reference = load_reference(REFERENCE_PATH)
    scenarios = [_measure(reference, frame, name) for name, frame in _scenario_frames(reference).items()]
    false_alerts = []
    for seed in (1, 2, 3):
        sample = reference.sample(n=1000, random_state=seed)
        result = _measure(reference, sample, f"sample_{seed}")
        false_alerts.append(
            {
                "seed": seed,
                "drifted_columns": result["drifted_columns"],
                "drift_share": result["drift_share"],
                "decision_at_0.20": result["decision_at_0.20"],
            }
        )

    output = {
        "reference": "data/splits/train/X_train.csv",
        "threshold_share": DEFAULT_THRESHOLD,
        "threshold_two_columns": 2 / len(reference.columns),
        "scenarios": scenarios,
        "false_alert_samples": false_alerts,
        "limits": [
            "0.20 is just below 4/19, so drift in fewer than 4 variables is not seen.",
            "The X_train samples are subsets of the reference, so the false-alert test is biased downward.",
        ],
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

    print("scenario | drifted columns | share | decision 0.20 | decision 2/19")
    for result in scenarios:
        print(
            f"{result['scenario']} | {','.join(result['drifted_columns'])} | "
            f"{result['drift_share']} | {result['decision_at_0.20']} | "
            f"{result['decision_at_2_over_19']}"
        )
    print("false alert samples")
    for result in false_alerts:
        print(
            f"seed={result['seed']} | {','.join(result['drifted_columns'])} | "
            f"{result['drift_share']} | {result['decision_at_0.20']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
