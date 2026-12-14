import pytest

from src.monitoring.drift import _extract_drift


def _metric(metric_type, value, column=None, threshold=None):
    config = {"type": f"evidently:metric_v2:{metric_type}"}
    if column is not None:
        config["column"] = column
    if threshold is not None:
        config["threshold"] = threshold
    return {"config": config, "value": value}


def _snapshot(count, share, scores):
    metrics = [_metric("DriftedColumnsCount", {"count": count, "share": share})]
    metrics.extend(
        _metric("ValueDrift", score, column=column, threshold=threshold)
        for column, (score, threshold) in scores.items()
    )
    return {"metrics": metrics, "tests": []}


def test_extracts_drifted_columns_from_value_drift_metrics():
    snapshot = _snapshot(
        4,
        4 / 19,
        {
            "tenure": (1.0, 0.1),
            "MonthlyCharges": (0.8, 0.1),
            "TotalCharges": (0.7, 0.1),
            "Contract": (0.2, 0.1),
            "gender": (0.1, 0.1),
        },
    )

    share, drifted, scores = _extract_drift(snapshot)

    assert share == 4 / 19
    assert drifted == ["tenure", "MonthlyCharges", "TotalCharges", "Contract"]
    assert scores["gender"] == 0.1


def test_extracts_no_drifted_columns():
    share, drifted, scores = _extract_drift(_snapshot(0, 0.0, {"tenure": (0.1, 0.1)}))

    assert share == 0.0
    assert drifted == []
    assert scores == {"tenure": 0.1}


def test_missing_drift_count_raises():
    with pytest.raises(RuntimeError, match="no drift count"):
        _extract_drift({"metrics": [], "tests": []})


def test_inconsistent_drift_count_raises():
    snapshot = _snapshot(4, 4 / 19, {"tenure": (1.0, 0.1)})

    with pytest.raises(RuntimeError, match="inconsistent"):
        _extract_drift(snapshot)
