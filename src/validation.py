"""Phase 4: Validation splits, non-negative clipping, metrics, and segment diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_squared_log_error,
)

from src.config import RAW_DATETIME_COLUMN


def make_competition_split(
    df: pd.DataFrame, train_max_day: int = 14
) -> tuple[pd.Index, pd.Index]:
    """Split labelled data into days 1-14 (train) and days 15-19 (validation)."""
    dt = pd.to_datetime(df[RAW_DATETIME_COLUMN], errors="raise")
    train_mask = dt.dt.day <= train_max_day
    val_mask = dt.dt.day > train_max_day
    return df.index[train_mask], df.index[val_mask]


def make_chronological_split(
    df: pd.DataFrame, cutoff_datetime: str = "2012-07-01"
) -> tuple[pd.Index, pd.Index]:
    """Split labelled data strictly forward in time at a continuous cutoff timestamp."""
    dt = pd.to_datetime(df[RAW_DATETIME_COLUMN], errors="raise")
    cutoff = pd.Timestamp(cutoff_datetime)
    train_mask = dt < cutoff
    val_mask = dt >= cutoff
    return df.index[train_mask], df.index[val_mask]


def clip_predictions(y_pred: np.ndarray | pd.Series) -> np.ndarray:
    """Clip negative predicted rental counts to zero prior to reporting or RMSLE."""
    return np.clip(np.asarray(y_pred, dtype=float), 0.0, None)


def compute_metrics(
    y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series
) -> dict[str, float]:
    """Compute RMSLE, MAE, and RMSE on non-negative clipped predictions."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_clipped = clip_predictions(y_pred)

    rmsle = float(np.sqrt(mean_squared_log_error(y_true_arr, y_pred_clipped)))
    mae = float(mean_absolute_error(y_true_arr, y_pred_clipped))
    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_clipped)))
    neg_count = int((np.asarray(y_pred, dtype=float) < 0).sum())

    return {
        "rmsle": rmsle,
        "mae": mae,
        "rmse": rmse,
        "raw_negative_predictions": neg_count,
    }


def compute_segment_errors(
    val_df: pd.DataFrame, y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series
) -> pd.DataFrame:
    """Evaluate RMSLE, MAE, and RMSE across operational segments (commute, day type, weather)."""
    dt = pd.to_datetime(val_df[RAW_DATETIME_COLUMN], errors="raise")
    hours = dt.dt.hour
    work = val_df["workingday"]

    frame = pd.DataFrame(
        {
            "y_true": np.asarray(y_true, dtype=float),
            "y_pred": clip_predictions(y_pred),
            "workingday": np.where(work == 1, "Working Day", "Non-Working Day"),
            "demand_regime": np.where(
                hours.isin([7, 8, 9, 17, 18, 19]) & (work == 1),
                "Commute Peak (Work 7-9, 17-19)",
                np.where(
                    hours.isin([0, 1, 2, 3, 4, 5]),
                    "Overnight Low (0-5)",
                    "Midday / Evening",
                ),
            ),
            "weather": "Weather " + val_df["weather"].astype(str),
            "season": "Season " + val_df["season"].astype(str),
        },
        index=val_df.index,
    )

    rows = []
    for group_col in ["workingday", "demand_regime", "weather", "season"]:
        for seg_name, grp in frame.groupby(group_col, sort=True):
            m = compute_metrics(grp["y_true"], grp["y_pred"])
            rows.append(
                {
                    "segment_group": group_col,
                    "segment": seg_name,
                    "n_rows": int(len(grp)),
                    "mean_actual": round(float(grp["y_true"].mean()), 2),
                    "mean_predicted": round(float(grp["y_pred"].mean()), 2),
                    "rmsle": round(m["rmsle"], 4),
                    "mae": round(m["mae"], 2),
                    "rmse": round(m["rmse"], 2),
                }
            )
    return pd.DataFrame(rows)
