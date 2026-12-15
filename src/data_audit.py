"""Phase 1: Reproducible dataset loading, audit checks, and leakage validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    RAW_DATETIME_COLUMN,
    RAW_INPUT_COLUMNS,
    REPORTS_DIR,
    TARGET_COLUMN,
    resolve_data_path,
)


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, test, and sampleSubmission CSVs sorted chronologically by datetime."""
    train_df = pd.read_csv(resolve_data_path("train.csv"))
    test_df = pd.read_csv(resolve_data_path("test.csv"))
    sample_sub_df = pd.read_csv(resolve_data_path("sampleSubmission.csv"))

    for df in (train_df, test_df):
        df[RAW_DATETIME_COLUMN] = pd.to_datetime(df[RAW_DATETIME_COLUMN], errors="raise")
        df.sort_values(RAW_DATETIME_COLUMN, inplace=True)
        df.reset_index(drop=True, inplace=True)

    return train_df, test_df, sample_sub_df


def count_missing_hourly_slots(df: pd.DataFrame, day_start: int, day_end: int) -> int:
    """Count expected hourly timestamps absent within the calendar day range of each month."""
    min_month = df[RAW_DATETIME_COLUMN].min().to_period("M")
    max_month = df[RAW_DATETIME_COLUMN].max().to_period("M")
    start_ts = min_month.start_time
    end_ts = max_month.end_time.replace(hour=23, minute=0, second=0)
    try:
        full_range = pd.date_range(start=start_ts, end=end_ts, freq="h")
    except ValueError:
        full_range = pd.date_range(start=start_ts, end=end_ts, freq="H")
    expected = full_range[(full_range.day >= day_start) & (full_range.day <= day_end)]
    observed = pd.DatetimeIndex(df[RAW_DATETIME_COLUMN])
    return int(len(expected.difference(observed)))


def run_data_audit(save_report: bool = True) -> dict[str, Any]:
    """Run Phase 1 audit checks and optionally write reports/data_audit.json."""
    train_df, test_df, sample_sub_df = load_datasets()

    # Verify casual + registered == count across all training rows
    component_mismatch = int(
        (train_df["casual"] + train_df["registered"] != train_df[TARGET_COLUMN]).sum()
    )

    # Verify competition split counts (days 1-14 train, days 15-19 validation)
    train_days_1_14 = int((train_df[RAW_DATETIME_COLUMN].dt.day <= 14).sum())
    val_days_15_19 = int((train_df[RAW_DATETIME_COLUMN].dt.day >= 15).sum())

    # Check alignment between test.csv and sampleSubmission.csv
    test_dt_strings = test_df[RAW_DATETIME_COLUMN].dt.strftime("%Y-%m-%d %H:%M:%S")
    sub_aligned = bool((test_dt_strings == sample_sub_df["datetime"]).all())

    # Check weather category counts and numeric ranges
    weather_counts_train = {
        int(k): int(v)
        for k, v in train_df["weather"].value_counts().sort_index().items()
    }
    weather_counts_test = {
        int(k): int(v)
        for k, v in test_df["weather"].value_counts().sort_index().items()
    }

    numeric_cols = ["temp", "atemp", "humidity", "windspeed"]
    numeric_ranges_train = {
        col: {
            "min": float(train_df[col].min()),
            "max": float(train_df[col].max()),
            "zero_count": int((train_df[col] == 0).sum()),
        }
        for col in numeric_cols
    }
    numeric_ranges_test = {
        col: {
            "min": float(test_df[col].min()),
            "max": float(test_df[col].max()),
            "zero_count": int((test_df[col] == 0).sum()),
        }
        for col in numeric_cols
    }

    audit: dict[str, Any] = {
        "shapes": {
            "train": list(train_df.shape),
            "test": list(test_df.shape),
            "sample_submission": list(sample_sub_df.shape),
        },
        "columns": {
            "train": list(train_df.columns),
            "test": list(test_df.columns),
            "raw_model_inputs": list(RAW_INPUT_COLUMNS),
            "leakage_excluded": ["casual", "registered", "count"],
        },
        "date_ranges": {
            "train_start": str(train_df[RAW_DATETIME_COLUMN].min()),
            "train_end": str(train_df[RAW_DATETIME_COLUMN].max()),
            "test_start": str(test_df[RAW_DATETIME_COLUMN].min()),
            "test_end": str(test_df[RAW_DATETIME_COLUMN].max()),
        },
        "quality_checks": {
            "empty_cells_train": int(train_df.isna().sum().sum()),
            "empty_cells_test": int(test_df.isna().sum().sum()),
            "duplicate_rows_train": int(train_df.duplicated().sum()),
            "duplicate_rows_test": int(test_df.duplicated().sum()),
            "duplicate_timestamps_train": int(
                train_df[RAW_DATETIME_COLUMN].duplicated().sum()
            ),
            "duplicate_timestamps_test": int(
                test_df[RAW_DATETIME_COLUMN].duplicated().sum()
            ),
            "missing_hourly_slots_train_days_1_19": count_missing_hourly_slots(
                train_df, 1, 19
            ),
            "missing_hourly_slots_test_days_20_end": count_missing_hourly_slots(
                test_df, 20, 31
            ),
            "casual_plus_registered_mismatch": component_mismatch,
            "test_and_sample_submission_aligned": sub_aligned,
        },
        "competition_internal_split": {
            "train_days_1_14_rows": train_days_1_14,
            "val_days_15_19_rows": val_days_15_19,
        },
        "target_summary": {
            "mean": round(float(train_df[TARGET_COLUMN].mean()), 2),
            "median": round(float(train_df[TARGET_COLUMN].median()), 2),
            "min": int(train_df[TARGET_COLUMN].min()),
            "max": int(train_df[TARGET_COLUMN].max()),
            "p95": round(float(train_df[TARGET_COLUMN].quantile(0.95)), 2),
            "skewness": round(float(train_df[TARGET_COLUMN].skew()), 3),
        },
        "weather_counts": {
            "train": weather_counts_train,
            "test": weather_counts_test,
        },
        "numeric_ranges": {
            "train": numeric_ranges_train,
            "test": numeric_ranges_test,
        },
    }

    if save_report:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        report_path = REPORTS_DIR / "data_audit.json"
        report_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    return audit


if __name__ == "__main__":
    summary = run_data_audit(save_report=True)
    print(json.dumps(summary, indent=2))
