"""Automated sanity and leakage-prevention tests for CycleSense Phases 1-6."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.config import MODELS_DIR, PROJECT_ROOT, RAW_INPUT_COLUMNS, REPORTS_DIR
from src.data_audit import load_datasets
from src.features import engineer_features, get_engineered_feature_names, validate_no_leakage
from src.validation import clip_predictions, compute_metrics, make_competition_split


def test_leakage_guard_rejects_forbidden_columns() -> None:
    sample = pd.DataFrame(
        {
            "datetime": ["2011-01-01 00:00:00"],
            "season": [1],
            "holiday": [0],
            "workingday": [0],
            "weather": [1],
            "temp": [10.0],
            "atemp": [12.0],
            "humidity": [70],
            "windspeed": [10.0],
            "casual": [3],
        }
    )
    with pytest.raises(ValueError, match="Target leakage detected"):
        engineer_features(sample)

    with pytest.raises(ValueError, match="Target leakage detected"):
        validate_no_leakage(["temp", "registered"])

    with pytest.raises(ValueError, match="Target leakage detected"):
        validate_no_leakage(["temp", "count"])


def test_train_and_test_engineered_columns_match_exactly() -> None:
    train_df, test_df, _ = load_datasets()
    X_train = engineer_features(train_df[RAW_INPUT_COLUMNS])
    X_test = engineer_features(test_df[RAW_INPUT_COLUMNS])

    expected_cols = get_engineered_feature_names(include_year=True, drop_atemp=False)
    assert list(X_train.columns) == expected_cols
    assert list(X_test.columns) == expected_cols
    assert not X_train.isna().any().any()
    assert not X_test.isna().any().any()
    assert "datetime" not in X_train.columns


def test_competition_split_counts_match_brief() -> None:
    train_df, _, _ = load_datasets()
    tr_idx, va_idx = make_competition_split(train_df, train_max_day=14)
    assert len(tr_idx) == 8026
    assert len(va_idx) == 2860
    assert set(tr_idx).isdisjoint(set(va_idx))


def test_negative_clipping_and_rmsle() -> None:
    y_true = np.array([10.0, 20.0])
    y_pred = np.array([-5.0, 20.0])
    clipped = clip_predictions(y_pred)
    assert (clipped >= 0.0).all()
    metrics = compute_metrics(y_true, y_pred)
    assert metrics["raw_negative_predictions"] == 1
    assert np.isfinite(metrics["rmsle"])


def test_saved_model_loads_in_fresh_process_and_submission_valid() -> None:
    model_path = MODELS_DIR / "cyclesense_pipeline.joblib"
    sub_path = REPORTS_DIR / "submission.csv"
    if not model_path.exists() or not sub_path.exists():
        pytest.skip("Model or submission artifact not yet generated.")

    code = (
        "import joblib, pandas as pd; "
        f"m = joblib.load(r'{model_path}'); "
        "df = pd.DataFrame([{'datetime': '2012-06-15 08:00:00', 'season': 2, "
        "'holiday': 0, 'workingday': 1, 'weather': 1, 'temp': 24.6, 'atemp': 28.0, "
        "'humidity': 55, 'windspeed': 12.0}]); "
        "p = m.predict(df); "
        "assert len(p) == 1 and float(p[0]) >= 0"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr

    sub = pd.read_csv(sub_path)
    _, _, sample = load_datasets()
    assert len(sub) == len(sample) == 6493
    assert list(sub.columns) == ["datetime", "count"]
    assert (sub["count"] >= 0).all()
