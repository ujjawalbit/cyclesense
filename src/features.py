"""Phase 3: Leakage-safe datetime and cyclical feature engineering."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import LEAKAGE_COLUMNS, RAW_DATETIME_COLUMN, RAW_INPUT_COLUMNS


def validate_no_leakage(columns: Iterable[str]) -> None:
    """Raise ValueError if target or target-component columns are present in predictors."""
    present = sorted(set(columns).intersection(LEAKAGE_COLUMNS))
    if present:
        raise ValueError(
            f"Target leakage detected! Forbidden columns present in input features: {present}"
        )


def get_engineered_feature_names(
    include_year: bool = True, drop_atemp: bool = False
) -> list[str]:
    """Return the exact deterministic ordered list of engineered predictor columns."""
    features = [
        "season",
        "holiday",
        "workingday",
        "weather",
        "temp",
    ]
    if not drop_atemp:
        features.append("atemp")
    features.extend(
        [
            "humidity",
            "windspeed",
            "hour",
            "weekday",
            "month",
        ]
    )
    if include_year:
        features.append("year")
    features.extend(
        [
            "is_weekend",
            "hour_sin",
            "hour_cos",
            "weekday_sin",
            "weekday_cos",
            "month_sin",
            "month_cos",
        ]
    )
    return features


def engineer_features(
    df: pd.DataFrame, include_year: bool = True, drop_atemp: bool = False
) -> pd.DataFrame:
    """Transform raw pre-hour inputs into engineered numeric and cyclical features.

    Strictly forbids target/component columns (casual, registered, count) and
    replaces raw datetime text with deterministic calendar and cyclical features.
    """
    validate_no_leakage(df.columns)

    missing_cols = [c for c in RAW_INPUT_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required input columns: {missing_cols}")

    dt = pd.to_datetime(df[RAW_DATETIME_COLUMN], errors="raise")

    out = pd.DataFrame(index=df.index)
    out["season"] = df["season"].astype(int)
    out["holiday"] = df["holiday"].astype(int)
    out["workingday"] = df["workingday"].astype(int)
    out["weather"] = df["weather"].astype(int)
    out["temp"] = df["temp"].astype(float)
    if not drop_atemp:
        out["atemp"] = df["atemp"].astype(float)
    out["humidity"] = df["humidity"].astype(float)
    out["windspeed"] = df["windspeed"].astype(float)

    hour = dt.dt.hour.astype(int)
    weekday = dt.dt.dayofweek.astype(int)
    month = dt.dt.month.astype(int)

    out["hour"] = hour
    out["weekday"] = weekday
    out["month"] = month
    if include_year:
        out["year"] = dt.dt.year.astype(int)
    out["is_weekend"] = (weekday >= 5).astype(int)

    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["weekday_sin"] = np.sin(2.0 * np.pi * weekday / 7.0)
    out["weekday_cos"] = np.cos(2.0 * np.pi * weekday / 7.0)
    out["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)

    expected_cols = get_engineered_feature_names(
        include_year=include_year, drop_atemp=drop_atemp
    )
    return out[expected_cols]


class CycleSenseFeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer wrapping engineer_features for end-to-end persistence."""

    def __init__(self, include_year: bool = True, drop_atemp: bool = False) -> None:
        self.include_year = include_year
        self.drop_atemp = drop_atemp

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None):
        self.feature_names_out_ = get_engineered_feature_names(
            include_year=self.include_year, drop_atemp=self.drop_atemp
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return engineer_features(
            X, include_year=self.include_year, drop_atemp=self.drop_atemp
        )

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array(
            get_engineered_feature_names(
                include_year=self.include_year, drop_atemp=self.drop_atemp
            ),
            dtype=object,
        )
