"""CycleSense Analytical Demand Forecasting Dashboard."""

from __future__ import annotations

import json
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sklearn
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure pickled custom transformer and target inverse function resolve cleanly
from src.config import (  # noqa: E402
    MODELS_DIR,
    RAW_INPUT_COLUMNS,
    REPORTS_DIR,
    SEASON_LABELS,
    WEATHER_LABELS,
    resolve_data_path,
)
from src.features import CycleSenseFeatureEngineer  # noqa: F401, E402
from src.modeling import expm1_clip_nonneg  # noqa: F401, E402
from src.validation import clip_predictions  # noqa: E402

st.set_page_config(
    page_title="CycleSense — Hourly Bicycle Demand Forecasting",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Semantic Chart Palette (Rule 17)
COLOR_ACTUAL = "#111827"
COLOR_PREDICTION = "#2563eb"
COLOR_TEST_FORECAST = "#1d4ed8"
COLOR_UNCERTAINTY_FILL = "rgba(37, 99, 235, 0.14)"
COLOR_SELECTED = "#15803d"
COLOR_WARNING = "#d97706"
COLOR_ERROR = "#dc2626"
COLOR_BASELINE = "#64748b"
COLOR_TRAIN_BAR = "#94a3b8"


def render_html(html: str) -> None:
    """Strip indentation and blank lines so Markdown never renders HTML as code blocks."""
    cleaned = "\n".join(line.lstrip() for line in html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def inject_restrained_css() -> None:
    """Apply clean, solid-surface analytical UI styles with consistent geometry and hierarchy."""
    render_html(
        """
        <style>
        :root {
          color-scheme: light;
          --cs-bg: #f8fafc;
          --cs-surface: #ffffff;
          --cs-surface-subtle: #f1f5f9;
          --cs-border: #e2e8f0;
          --cs-border-strong: #cbd5e1;
          --cs-text: #0f172a;
          --cs-text-secondary: #334155;
          --cs-text-muted: #475569;
          --cs-blue: #2563eb;
          --cs-green: #15803d;
          --cs-amber: #b45309;
          --cs-red: #dc2626;
          --cs-radius-card: 8px;
          --cs-radius-control: 6px;
          --cs-radius-tag: 4px;
        }

        .stApp {
          background-color: var(--cs-bg);
          color: var(--cs-text);
          font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
          font-size: 14.5px;
        }

        .block-container {
          padding-top: 1.25rem !important;
          padding-bottom: 2rem !important;
          padding-left: 1.75rem !important;
          padding-right: 1.75rem !important;
          max-width: 1440px !important;
        }

        /* Compact Page Header */
        .cs-header {
          display: flex;
          flex-wrap: wrap;
          align-items: flex-end;
          justify-content: space-between;
          gap: 0.75rem 1.5rem;
          padding-bottom: 0.85rem;
          border-bottom: 1px solid var(--cs-border);
          margin-bottom: 0.9rem;
        }

        .cs-title {
          font-size: 1.45rem;
          font-weight: 600;
          color: var(--cs-text);
          margin: 0 0 0.2rem 0;
          line-height: 1.25;
        }

        .cs-meta-line {
          font-size: 0.875rem;
          color: var(--cs-text-muted);
          margin: 0;
          line-height: 1.4;
        }

        .cs-partition-bar {
          display: flex;
          flex-wrap: wrap;
          gap: 0.5rem;
          align-items: center;
        }

        .cs-tag {
          display: inline-block;
          padding: 0.22rem 0.55rem;
          border-radius: var(--cs-radius-tag);
          font-size: 0.8125rem;
          font-weight: 500;
          background: var(--cs-surface);
          border: 1px solid var(--cs-border-strong);
          color: var(--cs-text-secondary);
          font-variant-numeric: tabular-nums;
        }

        .cs-tag-selected {
          background: #f0fdf4;
          border-color: #86efac;
          color: #14532d;
          font-weight: 600;
        }

        .cs-tag-prediction {
          background: #eff6ff;
          border-color: #93c5fd;
          color: #1e3a8a;
          font-weight: 600;
        }

        .cs-tag-warning {
          background: #fffbeb;
          border-color: #fcd34d;
          color: #78350f;
          font-weight: 600;
        }

        /* Consistent Tab Navigation */
        div[data-testid="stTabs"] [data-baseweb="tab-list"] {
          gap: 0.25rem;
          background: var(--cs-surface);
          padding: 0.25rem;
          border-radius: var(--cs-radius-card);
          border: 1px solid var(--cs-border);
          width: fit-content;
          margin-bottom: 1rem;
        }

        div[data-testid="stTabs"] button[role="tab"],
        div[data-testid="stTabs"] [data-baseweb="tab"] {
          border-radius: var(--cs-radius-control) !important;
          padding: 0.45rem 1rem !important;
          min-height: 36px !important;
          font-size: 0.9rem !important;
          font-weight: 600 !important;
          color: var(--cs-text-secondary) !important;
          background: transparent !important;
          border: 1px solid transparent !important;
          transition: background-color 0.15s ease, color 0.15s ease;
        }

        div[data-testid="stTabs"] button[role="tab"]:hover {
          background: var(--cs-surface-subtle) !important;
          color: var(--cs-text) !important;
        }

        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"],
        div[data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] {
          background: var(--cs-text) !important;
          color: #ffffff !important;
          border-color: var(--cs-text) !important;
        }

        div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
        div[data-testid="stTabs"] [data-baseweb="tab-border"] {
          display: none !important;
        }

        /* 4-Column Flat KPI Row */
        .cs-kpi-row {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
          gap: 0.85rem;
          margin-bottom: 1rem;
        }

        .cs-kpi-cell {
          background: var(--cs-surface);
          border: 1px solid var(--cs-border);
          border-radius: var(--cs-radius-card);
          padding: 0.9rem 1.05rem;
          min-width: 0;
        }

        .cs-kpi-label {
          font-size: 0.8125rem;
          font-weight: 600;
          color: var(--cs-text-muted);
          margin-bottom: 0.25rem;
        }

        .cs-kpi-value {
          font-size: 1.55rem;
          font-weight: 600;
          color: var(--cs-text);
          line-height: 1.2;
          margin-bottom: 0.2rem;
          font-variant-numeric: tabular-nums;
        }

        .cs-kpi-ci {
          font-size: 0.8125rem;
          font-weight: 500;
          color: var(--cs-blue);
          margin-bottom: 0.25rem;
          font-variant-numeric: tabular-nums;
        }

        .cs-kpi-note {
          font-size: 0.8125rem;
          color: var(--cs-text-muted);
          line-height: 1.4;
        }

        /* Single-Level Section Containers */
        div[data-testid="stVerticalBlockBorderWrapper"] {
          background: var(--cs-surface);
          border: 1px solid var(--cs-border) !important;
          border-radius: var(--cs-radius-card) !important;
          box-shadow: none !important;
          padding: 1rem 1.15rem !important;
        }

        .cs-section-title {
          font-size: 1.05rem;
          font-weight: 600;
          color: var(--cs-text);
          margin: 0 0 0.2rem 0;
        }

        .cs-section-caption {
          font-size: 0.875rem;
          color: var(--cs-text-muted);
          margin: 0 0 0.75rem 0;
          line-height: 1.45;
        }

        .cs-note-bar {
          background: var(--cs-surface-subtle);
          border-left: 3px solid var(--cs-blue);
          border-radius: 0 var(--cs-radius-control) var(--cs-radius-control) 0;
          padding: 0.65rem 0.9rem;
          font-size: 0.875rem;
          color: var(--cs-text-secondary);
          line-height: 1.45;
          margin-top: 0.5rem;
        }

        .cs-gov-table {
          width: 100%;
          border-collapse: collapse;
          font-size: 0.875rem;
          color: var(--cs-text);
        }

        .cs-gov-table th,
        .cs-gov-table td {
          text-align: left;
          padding: 0.5rem 0.65rem;
          border-bottom: 1px solid var(--cs-border);
          vertical-align: top;
          line-height: 1.42;
        }

        .cs-gov-table th {
          width: 30%;
          font-weight: 600;
          color: var(--cs-text-secondary);
          background: var(--cs-bg);
        }

        .cs-forecast-readout {
          padding: 0.75rem 0 0.9rem 0;
          border-bottom: 1px solid var(--cs-border);
          margin-bottom: 0.85rem;
        }

        .cs-forecast-number {
          font-size: 2rem;
          font-weight: 600;
          color: var(--cs-text);
          line-height: 1.15;
          font-variant-numeric: tabular-nums;
          margin: 0.15rem 0 0.35rem 0;
        }

        @media (forced-colors: active) {
          .cs-kpi-cell,
          .cs-tag,
          .cs-note-bar,
          div[data-testid="stVerticalBlockBorderWrapper"] {
            border: 1px solid CanvasText !important;
            background: Canvas !important;
            color: CanvasText !important;
          }
        }
        </style>
        """
    )


@st.cache_resource
def load_saved_pipeline():
    """Load the persisted winning scikit-learn pipeline from models/cyclesense_pipeline.joblib."""
    return joblib.load(MODELS_DIR / "cyclesense_pipeline.joblib")


@st.cache_data
def load_dashboard_data() -> dict[str, Any]:
    """Load datasets, saved model metadata, and Phase 1-6 validation artifacts."""
    train_df = pd.read_csv(resolve_data_path("train.csv"))
    train_df["datetime"] = pd.to_datetime(train_df["datetime"], errors="raise")
    train_df.sort_values("datetime", inplace=True)
    train_df["hour"] = train_df["datetime"].dt.hour
    train_df["weekday"] = train_df["datetime"].dt.dayofweek
    train_df["month"] = train_df["datetime"].dt.month
    train_df["year"] = train_df["datetime"].dt.year
    train_df["day_type"] = np.where(
        train_df["workingday"] == 1, "Working Day", "Non-Working Day"
    )
    train_df["season_label"] = train_df["season"].map(SEASON_LABELS)
    train_df["weather_label"] = train_df["weather"].map(WEATHER_LABELS)

    test_df = pd.read_csv(resolve_data_path("test.csv"))
    test_df["datetime"] = pd.to_datetime(test_df["datetime"], errors="raise")
    submission_df = pd.read_csv(REPORTS_DIR / "submission.csv")
    submission_df["datetime"] = pd.to_datetime(submission_df["datetime"], errors="raise")
    test_forecast_df = test_df.merge(submission_df, on="datetime", how="inner")
    test_forecast_df["hour"] = test_forecast_df["datetime"].dt.hour
    test_forecast_df["day_type"] = np.where(
        test_forecast_df["workingday"] == 1, "Working Day", "Non-Working Day"
    )

    metadata = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    audit = json.loads((REPORTS_DIR / "data_audit.json").read_text(encoding="utf-8"))
    comparison_df = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
    ablation_df = pd.read_csv(REPORTS_DIR / "atemp_ablation.csv")
    val_preds_df = pd.read_csv(REPORTS_DIR / "validation_predictions.csv")
    val_preds_df["datetime"] = pd.to_datetime(val_preds_df["datetime"], errors="raise")
    val_preds_df["hour"] = val_preds_df["datetime"].dt.hour
    val_preds_df["day_type"] = np.where(
        val_preds_df["workingday"] == 1, "Working Day", "Non-Working Day"
    )
    segment_df = pd.read_csv(REPORTS_DIR / "winner_segment_errors.csv")
    importance_df = pd.read_csv(REPORTS_DIR / "winner_feature_importance.csv")

    return {
        "train_df": train_df,
        "test_forecast_df": test_forecast_df,
        "metadata": metadata,
        "audit": audit,
        "comparison_df": comparison_df,
        "ablation_df": ablation_df,
        "val_preds_df": val_preds_df,
        "segment_df": segment_df,
        "importance_df": importance_df,
        "submission_df": submission_df,
    }


@st.cache_data
def compute_bootstrap_metric_cis(
    val_preds_df: pd.DataFrame, n_boot: int = 400, seed: int = 42
) -> dict[str, tuple[float, float]]:
    """Compute empirical 95% bootstrap confidence intervals for RMSLE, MAE, and RMSE."""
    y_true = val_preds_df["count"].to_numpy(dtype=float)
    y_pred = np.clip(val_preds_df["predicted"].to_numpy(dtype=float), 0.0, None)
    n = len(y_true)
    rng = np.random.default_rng(seed)

    abs_err = np.abs(y_true - y_pred)
    sq_err = (y_true - y_pred) ** 2
    sq_log_err = (np.log1p(y_pred) - np.log1p(y_true)) ** 2

    idx = rng.integers(0, n, size=(n_boot, n))
    maes = abs_err[idx].mean(axis=1)
    rmses = np.sqrt(sq_err[idx].mean(axis=1))
    rmsles = np.sqrt(sq_log_err[idx].mean(axis=1))

    return {
        "rmsle": (float(np.quantile(rmsles, 0.025)), float(np.quantile(rmsles, 0.975))),
        "mae": (float(np.quantile(maes, 0.025)), float(np.quantile(maes, 0.975))),
        "rmse": (float(np.quantile(rmses, 0.025)), float(np.quantile(rmses, 0.975))),
    }


def apply_plotly_standards(fig: go.Figure, height: int = 400) -> go.Figure:
    """Apply restrained chart typography, minimal gridlines, and subtle state-change transitions."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(
            family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
            color="#0f172a",
            size=13,
        ),
        title_font=dict(color="#0f172a", size=14.5),
        margin=dict(l=52, r=24, t=52, b=48),
        uirevision="cyclesense-state",
        transition=dict(duration=320, easing="cubic-in-out"),
        legend=dict(
            bgcolor="#ffffff",
            bordercolor="#e2e8f0",
            borderwidth=1,
            font=dict(size=12.5, color="#334155"),
        ),
        hoverlabel=dict(bgcolor="#ffffff", font_color="#0f172a", font_size=12.5),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="#f1f5f9",
        linecolor="#cbd5e1",
        title_font=dict(size=13, color="#334155"),
        tickfont=dict(size=12, color="#475569"),
        zeroline=False,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#f1f5f9",
        linecolor="#cbd5e1",
        title_font=dict(size=13, color="#334155"),
        tickfont=dict(size=12, color="#475569"),
        zeroline=False,
    )
    return fig


def infer_season_from_month(month: int) -> int:
    """Map calendar month (1-12) to dataset season code (1=Spring..4=Winter)."""
    if month in (3, 4, 5):
        return 1
    if month in (6, 7, 8):
        return 2
    if month in (9, 10, 11):
        return 3
    return 4


def demand_regime_tag(predicted_count: float) -> tuple[str, str]:
    """Return plain-text demand regime label and semantic tag class."""
    if predicted_count >= 400:
        return "Peak Demand (>= 400 bikes/hr)", "cs-tag-prediction"
    if predicted_count >= 250:
        return "High Demand (250–399 bikes/hr)", "cs-tag-prediction"
    if predicted_count >= 100:
        return "Moderate Demand (100–249 bikes/hr)", "cs-tag-selected"
    return "Low Demand (< 100 bikes/hr)", "cs-tag-warning"


def predict_single_hour(pipeline, row_dict: dict[str, Any]) -> float:
    """Run the saved pipeline on a single raw input dictionary and clip at zero."""
    df_row = pd.DataFrame([row_dict])[RAW_INPUT_COLUMNS]
    return float(clip_predictions(pipeline.predict(df_row))[0])


def render_header(data: dict[str, Any]) -> None:
    """Render concise technical header identifying model, version, and data splits."""
    metadata: dict[str, Any] = data["metadata"]
    audit: dict[str, Any] = data["audit"]
    sk_ver = getattr(sklearn, "__version__", "1.6.1")
    prim = metadata["primary_split"]

    render_html(
        f"""
        <header class="cs-header">
          <div>
            <h1 class="cs-title">CycleSense — Hourly Bicycle Demand Forecasting</h1>
            <p class="cs-meta-line">
              Model: <strong>{metadata['winner_model']}</strong> · Pipeline v1.0 (scikit-learn {sk_ver}) ·
              Data: Capital Bikeshare Washington, D.C. ({audit['date_ranges']['train_start'][:10]} to {audit['date_ranges']['train_end'][:10]})
            </p>
          </div>
          <div class="cs-partition-bar">
            <span class="cs-tag">Train: {prim['train_rows']:,} hrs (Days 1–14)</span>
            <span class="cs-tag cs-tag-selected">Validation: {prim['val_rows']:,} hrs (Days 15–19)</span>
            <span class="cs-tag cs-tag-prediction">Test: {metadata['test_prediction_rows']:,} hrs (Labels Hidden)</span>
          </div>
        </header>
        """
    )


def render_command_center(data: dict[str, Any]) -> None:
    """Section 1: Key validation metrics, Actual-vs-Predicted Hourly Profile, Overfitting & Provenance."""
    val_preds_df: pd.DataFrame = data["val_preds_df"]
    test_forecast_df: pd.DataFrame = data["test_forecast_df"]
    comp_df: pd.DataFrame = data["comparison_df"]
    metadata: dict[str, Any] = data["metadata"]
    audit: dict[str, Any] = data["audit"]

    cis = compute_bootstrap_metric_cis(val_preds_df)
    prim_split = metadata["primary_split"]
    chrono_split = metadata["chronological_split"]

    prim_comp = comp_df[comp_df["split"] == "competition_days_1_14_vs_15_19"].copy()
    winner_row = prim_comp[prim_comp["model"] == metadata["winner_model"]].iloc[0]
    time_base_row = prim_comp[
        prim_comp["model"] == "Baseline (Hour x WorkingDay Mean)"
    ].iloc[0]
    rf_row = prim_comp[prim_comp["model"] == "Random Forest (Log Target)"].iloc[0]

    train_rmsle = float(winner_row["train_rmsle"])
    val_rmsle = float(winner_row["val_rmsle"])
    gen_gap = val_rmsle - train_rmsle
    rf_gap = float(rf_row["val_rmsle"]) - float(rf_row["train_rmsle"])
    rmsle_impr_pct = (
        (float(time_base_row["val_rmsle"]) - val_rmsle)
        / float(time_base_row["val_rmsle"])
    ) * 100.0

    # Tier 1: 4 Contextual KPI Cells
    render_html(
        f"""
        <div class="cs-kpi-row">
          <div class="cs-kpi-cell">
            <div class="cs-kpi-label">Validation RMSLE (Primary Metric)</div>
            <div class="cs-kpi-value">{val_rmsle:.4f}</div>
            <div class="cs-kpi-ci">95% Bootstrap CI: [{cis['rmsle'][0]:.4f}, {cis['rmsle'][1]:.4f}]</div>
            <div class="cs-kpi-note">
              Days 15–19 held-out split (n={prim_split['val_rows']:,}). {rmsle_impr_pct:.1f}% lower log error than Hour×WorkingDay baseline ({float(time_base_row['val_rmsle']):.4f}).
            </div>
          </div>

          <div class="cs-kpi-cell">
            <div class="cs-kpi-label">Mean Absolute Error (MAE) &amp; RMSE</div>
            <div class="cs-kpi-value">{prim_split['winner_val_mae']:.2f} bikes/hr</div>
            <div class="cs-kpi-ci">MAE 95% CI: [{cis['mae'][0]:.2f}, {cis['mae'][1]:.2f}] · RMSE: {prim_split['winner_val_rmse']:.2f}</div>
            <div class="cs-kpi-note">
              RMSE 95% CI: [{cis['rmse'][0]:.1f}, {cis['rmse'][1]:.1f}] bikes/hr. Zero negative predictions prior to clipping.
            </div>
          </div>

          <div class="cs-kpi-cell">
            <div class="cs-kpi-label">Generalization Gap (Val − Train RMSLE)</div>
            <div class="cs-kpi-value">+{gen_gap:.4f}</div>
            <div class="cs-kpi-ci">Train: {train_rmsle:.4f} → Validation: {val_rmsle:.4f}</div>
            <div class="cs-kpi-note">
              Lower variance than Random Forest (+{rf_gap:.4f} gap; train 0.1554, val 0.3235); avoids Linear underfitting (0.8155).
            </div>
          </div>

          <div class="cs-kpi-cell">
            <div class="cs-kpi-label">Chronological Holdout &amp; Test Horizon</div>
            <div class="cs-kpi-value">{chrono_split['winner_val_rmsle']:.4f} RMSLE</div>
            <div class="cs-kpi-ci">Jul–Dec 2012 Holdout (n={chrono_split['val_rows']:,} hrs)</div>
            <div class="cs-kpi-note">
              MAE {chrono_split['winner_val_mae']:.1f} bikes/hr forward in time. Final pipeline refit on all {metadata['final_training_rows']:,} rows for {metadata['test_prediction_rows']:,} test hours.
            </div>
          </div>
        </div>
        """
    )

    # Tier 2: Primary Analytical Chart — Actual vs Predicted Hourly Profile
    with st.container(border=True):
        render_html(
            """
            <h2 class="cs-section-title">Actual vs. Predicted Hourly Demand Profile (Held-Out Validation &amp; Test Horizon)</h2>
            <p class="cs-section-caption">
              Comparison of observed actuals and Gradient Boosting predictions across <strong>Working Days (n = 1,900 hrs)</strong> and
              <strong>Non-Working Days (n = 960 hrs)</strong> during Days 15–19 of each month (2011-01-15 to 2012-12-19, n = 2,860 validation hours).
            </p>
            """
        )

        ctrl_1, ctrl_2 = st.columns([1.35, 1.0])
        with ctrl_1:
            band_mode = st.radio(
                "Forecast Uncertainty Interval:",
                options=[
                    "95% Confidence Interval of Hourly Mean (±1.96 × SE)",
                    "80% Individual-Hour Empirical Prediction Band (P10–P90 Residuals)",
                ],
                horizontal=True,
                key="cc_band_mode",
            )
        with ctrl_2:
            show_test_horizon = st.checkbox(
                "Overlay Out-of-Sample Test Forecast (Days 20–End, n = 6,493 unlabelled hrs)",
                value=True,
                key="cc_show_test_horizon",
            )

        def summarize_hourly(df_sub: pd.DataFrame) -> pd.DataFrame:
            rows = []
            for hr in range(24):
                sub = df_sub[df_sub["hour"] == hr]
                actual_arr = sub["count"].to_numpy(dtype=float)
                pred_arr = sub["predicted"].to_numpy(dtype=float)
                res_arr = actual_arr - pred_arr
                n_hr = len(sub)
                mean_act = float(np.mean(actual_arr))
                mean_pred = float(np.mean(pred_arr))
                se_res = float(np.std(res_arr, ddof=1) / np.sqrt(n_hr)) if n_hr > 1 else 0.0
                if "95% Confidence" in band_mode:
                    low_b = max(0.0, mean_pred - 1.96 * se_res)
                    high_b = mean_pred + 1.96 * se_res
                else:
                    low_b = max(0.0, mean_pred + float(np.quantile(res_arr, 0.10)))
                    high_b = mean_pred + float(np.quantile(res_arr, 0.90))
                rows.append(
                    {
                        "hour": hr,
                        "n": n_hr,
                        "actual_mean": mean_act,
                        "pred_mean": mean_pred,
                        "band_low": low_b,
                        "band_high": high_b,
                    }
                )
            return pd.DataFrame(rows)

        work_val_summary = summarize_hourly(val_preds_df[val_preds_df["workingday"] == 1])
        nonwork_val_summary = summarize_hourly(val_preds_df[val_preds_df["workingday"] == 0])

        work_test_mean = (
            test_forecast_df[test_forecast_df["workingday"] == 1]
            .groupby("hour", as_index=False)["count"]
            .mean()
        )
        nonwork_test_mean = (
            test_forecast_df[test_forecast_df["workingday"] == 0]
            .groupby("hour", as_index=False)["count"]
            .mean()
        )

        fig_main = make_subplots(
            rows=1,
            cols=2,
            shared_yaxes=True,
            horizontal_spacing=0.06,
            subplot_titles=(
                "Working Days (Mon–Fri, Non-Holiday · Validation n = 1,900 hrs)",
                "Non-Working Days (Weekends & Holidays · Validation n = 960 hrs)",
            ),
        )

        band_label = (
            "95% CI of Mean Forecast"
            if "95% Confidence" in band_mode
            else "80% Empirical Residual Band"
        )

        for col_idx, (summary_df, test_df_hr, show_leg) in enumerate(
            [
                (work_val_summary, work_test_mean, True),
                (nonwork_val_summary, nonwork_test_mean, False),
            ],
            start=1,
        ):
            hrs = summary_df["hour"].tolist()
            fig_main.add_trace(
                go.Scatter(
                    x=hrs + hrs[::-1],
                    y=summary_df["band_high"].tolist() + summary_df["band_low"].tolist()[::-1],
                    fill="toself",
                    fillcolor=COLOR_UNCERTAINTY_FILL,
                    line=dict(color="rgba(255,255,255,0)"),
                    hoverinfo="skip",
                    name=band_label,
                    showlegend=show_leg,
                ),
                row=1,
                col=col_idx,
            )
            fig_main.add_trace(
                go.Scatter(
                    x=hrs,
                    y=summary_df["actual_mean"],
                    mode="lines+markers",
                    name="Actual Demand (Validation Days 15–19)",
                    line=dict(color=COLOR_ACTUAL, width=2.5),
                    marker=dict(size=5.5, color=COLOR_ACTUAL),
                    hovertemplate="Hour %{x:02d}:00<br>Actual Mean: %{y:.1f} bikes/hr<extra></extra>",
                    showlegend=show_leg,
                ),
                row=1,
                col=col_idx,
            )
            fig_main.add_trace(
                go.Scatter(
                    x=hrs,
                    y=summary_df["pred_mean"],
                    mode="lines+markers",
                    name="Predicted Demand (Gradient Boosting)",
                    line=dict(color=COLOR_PREDICTION, width=2.4, dash="dash"),
                    marker=dict(size=5.5, symbol="diamond", color=COLOR_PREDICTION),
                    hovertemplate="Hour %{x:02d}:00<br>Predicted Mean: %{y:.1f} bikes/hr<extra></extra>",
                    showlegend=show_leg,
                ),
                row=1,
                col=col_idx,
            )
            if show_test_horizon:
                fig_main.add_trace(
                    go.Scatter(
                        x=test_df_hr["hour"],
                        y=test_df_hr["count"],
                        mode="lines",
                        name="Test Horizon Forecast (Days 20–End, Unlabelled)",
                        line=dict(color=COLOR_TEST_FORECAST, width=1.8, dash="dot"),
                        hovertemplate="Hour %{x:02d}:00<br>Test Forecast Mean: %{y:.1f} bikes/hr<extra></extra>",
                        showlegend=show_leg,
                    ),
                    row=1,
                    col=col_idx,
                )

        w_8 = work_val_summary.loc[work_val_summary["hour"] == 8].iloc[0]
        w_17 = work_val_summary.loc[work_val_summary["hour"] == 17].iloc[0]
        nw_13 = nonwork_val_summary.loc[nonwork_val_summary["hour"] == 13].iloc[0]

        for x_val, y_val, label, ax_off, col_num in [
            (
                8,
                float(w_8["actual_mean"]),
                f"08:00 Peak · Act {w_8['actual_mean']:.0f} | Pred {w_8['pred_mean']:.0f}",
                -32,
                1,
            ),
            (
                17,
                float(w_17["actual_mean"]),
                f"17:00 Peak · Act {w_17['actual_mean']:.0f} | Pred {w_17['pred_mean']:.0f}",
                18,
                1,
            ),
            (
                13,
                float(nw_13["actual_mean"]),
                f"13:00 Peak · Act {nw_13['actual_mean']:.0f} | Pred {nw_13['pred_mean']:.0f}",
                0,
                2,
            ),
        ]:
            fig_main.add_annotation(
                x=x_val,
                y=y_val,
                text=label,
                showarrow=True,
                arrowhead=2,
                arrowcolor="#475569",
                ax=ax_off,
                ay=-40,
                bgcolor="#ffffff",
                bordercolor="#cbd5e1",
                font=dict(size=11.5, color="#0f172a"),
                row=1,
                col=col_num,
            )

        max_y_plot = max(
            float(work_val_summary["band_high"].max()),
            float(work_val_summary["actual_mean"].max()),
            float(nonwork_val_summary["band_high"].max()),
        )
        fig_main.update_xaxes(title_text="Hour of Day (00:00 – 23:00)", dtick=2, row=1, col=1)
        fig_main.update_xaxes(title_text="Hour of Day (00:00 – 23:00)", dtick=2, row=1, col=2)
        fig_main.update_yaxes(
            title_text="Mean Hourly Bike Rentals (bikes / hour)",
            range=[0, max_y_plot * 1.18],
            row=1,
            col=1,
        )
        apply_plotly_standards(fig_main, height=460)
        fig_main.update_layout(
            margin=dict(l=54, r=24, t=92, b=52),
            legend=dict(orientation="h", yanchor="bottom", y=1.10, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_main, use_container_width=True)

        st.caption(
            "Solid black: observed validation actuals (Days 15–19). Dashed blue with shaded band: Gradient Boosting predictions and selected uncertainty interval. "
            "Dotted blue: mean forecast across the 6,493 unlabelled test hours (Days 20–end)."
        )

    # Tier 3: Overfitting Diagnostic & Model Governance
    col_l, col_r = st.columns([1.1, 1.0], gap="medium")

    with col_l:
        with st.container(border=True):
            render_html(
                """
                <h2 class="cs-section-title">Overfitting / Underfitting Diagnostic (Train vs. Validation RMSLE)</h2>
                <p class="cs-section-caption">
                  In-sample training error compared against held-out validation error across baselines and all five candidate algorithms.
                </p>
                """
            )
            diag_split = st.radio(
                "Evaluation Split:",
                options=[
                    "Primary Competition Split (Days 1–14 Train vs. Days 15–19 Val)",
                    "Chronological Forward Split (Before vs. From 2012-07-01)",
                ],
                horizontal=True,
                key="cc_diag_split",
            )
            diag_key = (
                "competition_days_1_14_vs_15_19"
                if "Primary" in diag_split
                else "chronological_before_vs_after_2012_07_01"
            )
            sub_diag = comp_df[comp_df["split"] == diag_key].copy()
            keep_models = [
                "Gradient Boosting (Log Target)",
                "Random Forest (Log Target)",
                "Decision Tree (Raw Target)",
                "Gradient Boosting (Raw Target)",
                "Baseline (Hour x WorkingDay Mean)",
                "Ridge Regression (Log Target)",
                "Linear Regression (Log Target)",
                "Baseline (Global Mean)",
            ]
            sub_diag = sub_diag[sub_diag["model"].isin(keep_models)].sort_values(
                "val_rmsle", ascending=True
            )

            val_bar_colors = [
                COLOR_SELECTED
                if m == metadata["winner_model"]
                else (COLOR_BASELINE if f == "Baseline" else COLOR_PREDICTION)
                for m, f in zip(sub_diag["model"], sub_diag["family"])
            ]

            fig_ov = go.Figure()
            fig_ov.add_trace(
                go.Bar(
                    y=sub_diag["model"],
                    x=sub_diag["train_rmsle"],
                    name="Train RMSLE (In-Sample)",
                    orientation="h",
                    marker_color=COLOR_TRAIN_BAR,
                    hovertemplate="%{y}<br>Train RMSLE: %{x:.4f}<extra></extra>",
                )
            )
            fig_ov.add_trace(
                go.Bar(
                    y=sub_diag["model"],
                    x=sub_diag["val_rmsle"],
                    name="Validation RMSLE (Held-Out)",
                    orientation="h",
                    marker_color=val_bar_colors,
                    text=[f"{v:.4f}" for v in sub_diag["val_rmsle"]],
                    textposition="outside",
                    hovertemplate="%{y}<br>Validation RMSLE: %{x:.4f}<extra></extra>",
                )
            )
            fig_ov.update_yaxes(autorange="reversed", title_text=None)
            fig_ov.update_xaxes(
                title_text="RMSLE (Lower is Better)",
                range=[0, float(sub_diag["val_rmsle"].max()) * 1.18],
            )
            apply_plotly_standards(fig_ov, height=400)
            fig_ov.update_layout(
                barmode="group",
                margin=dict(l=12, r=36, t=42, b=42),
                legend=dict(orientation="h", y=1.08, x=0.5, xanchor="center"),
            )
            st.plotly_chart(fig_ov, use_container_width=True)

    with col_r:
        with st.container(border=True):
            render_html(
                f"""
                <h2 class="cs-section-title">Model Provenance, Data Partitions &amp; Selection Rationale</h2>
                <p class="cs-section-caption">
                  Exact specification of training/validation/test separation, baselines, and selection criteria.
                </p>
                <table class="cs-gov-table">
                  <tr>
                    <th>Selected Model &amp; Version</th>
                    <td><strong>GradientBoostingRegressor</strong> with <code>log1p(count)</code> target transform (300 trees, depth 5, lr 0.05) · Pipeline v1.0 (<code>scikit-learn 1.6.1</code>).</td>
                  </tr>
                  <tr>
                    <th>Training Partition</th>
                    <td><code>data/train.csv</code> ({audit['shapes']['train'][0]:,} labelled hrs, {audit['date_ranges']['train_start'][:10]} to {audit['date_ranges']['train_end'][:10]}). Primary fit on Days 1–14 (<strong>{prim_split['train_rows']:,} hrs</strong>); final production model refit on all {metadata['final_training_rows']:,} hrs.</td>
                  </tr>
                  <tr>
                    <th>Validation Partitions</th>
                    <td><strong>Primary:</strong> Days 15–19 of each month (<strong>{prim_split['val_rows']:,} hrs</strong>).<br/><strong>Chronological:</strong> Jul–Dec 2012 (<strong>{chrono_split['val_rows']:,} hrs</strong>) trained on Jan 2011–Jun 2012 (8,151 hrs).</td>
                  </tr>
                  <tr>
                    <th>Test Dataset (Unlabelled)</th>
                    <td><code>data/test.csv</code> (Days 20–end, <strong>{metadata['test_prediction_rows']:,} hrs</strong>). Ground-truth labels hidden; used solely for out-of-sample submission forecasts (mean {metadata['test_prediction_summary']['mean']:.1f}, range {metadata['test_prediction_summary']['min']:.1f}–{metadata['test_prediction_summary']['max']:.1f}).</td>
                  </tr>
                  <tr>
                    <th>Baseline Definitions</th>
                    <td><strong>Time-Aware Baseline:</strong> Training mean by <code>(hour, workingday)</code> (Val RMSLE 0.5738, MAE 70.84).<br/><strong>Global Mean Baseline:</strong> Constant training mean (Val RMSLE 1.5237, MAE 142.90).</td>
                  </tr>
                  <tr>
                    <th>Selection Justification</th>
                    <td>Ranked #1 on RMSLE (0.3060, 95% CI [{cis['rmsle'][0]:.4f}, {cis['rmsle'][1]:.4f}]), MAE (28.15), RMSE (46.32), and Chronological RMSLE (0.3275), with 0 negative predictions and lower overfitting than Random Forest.</td>
                  </tr>
                  <tr>
                    <th>Leakage Controls</th>
                    <td><code>casual</code>, <code>registered</code>, and <code>count</code> excluded from predictors <code>X</code>. Preprocessors fit exclusively on training partitions.</td>
                  </tr>
                </table>
                """
            )


def render_demand_explorer(train_df: pd.DataFrame) -> None:
    """Section 2: Interactive exploration of calendar, seasonal, and weather patterns."""
    with st.container(border=True):
        render_html(
            """
            <h2 class="cs-section-title">Historical Demand Explorer (Capital Bikeshare Training Data, 2011–2012, n = 10,886 hrs)</h2>
            <p class="cs-section-caption">Filter historical hourly observations by year, season, weather category, and day type.</p>
            """
        )
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            year_sel = st.selectbox("Year", ["All Years", "2011", "2012"], key="de_year")
        with c2:
            season_opts = list(SEASON_LABELS.values())
            season_sel = st.multiselect(
                "Season", options=season_opts, default=season_opts, key="de_season"
            )
        with c3:
            weather_opts = list(WEATHER_LABELS.values())
            weather_sel = st.multiselect(
                "Weather Category", options=weather_opts, default=weather_opts, key="de_weather"
            )
        with c4:
            day_sel = st.selectbox(
                "Day Type", ["All", "Working Day", "Non-Working Day"], key="de_day"
            )

    df_ex = train_df.copy()
    if year_sel != "All Years":
        df_ex = df_ex[df_ex["year"] == int(year_sel)]
    if season_sel:
        df_ex = df_ex[df_ex["season_label"].isin(season_sel)]
    if weather_sel:
        df_ex = df_ex[df_ex["weather_label"].isin(weather_sel)]
    if day_sel != "All":
        df_ex = df_ex[df_ex["day_type"] == day_sel]

    if df_ex.empty:
        st.warning("No historical records match these filters.")
        return

    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        with st.container(border=True):
            month_names = {
                1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
                7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
            }
            monthly = (
                df_ex.groupby(["month", "year"], as_index=False)["count"]
                .mean()
                .assign(
                    Month=lambda d: d["month"].map(month_names),
                    Year=lambda d: d["year"].astype(str),
                )
            )
            fig_month = px.bar(
                monthly,
                x="Month",
                y="count",
                color="Year",
                barmode="group",
                color_discrete_map={"2011": COLOR_TRAIN_BAR, "2012": COLOR_ACTUAL},
                category_orders={"Month": list(month_names.values())},
                labels={"count": "Mean Hourly Rentals (bikes / hour)"},
                title="Monthly Mean Observed Demand by Year (2011 vs. 2012)",
            )
            apply_plotly_standards(fig_month, height=350)
            st.plotly_chart(fig_month, use_container_width=True)

    with col_right:
        with st.container(border=True):
            w_df = (
                df_ex.groupby(["weather", "weather_label"], as_index=False)["count"]
                .agg(mean_count="mean", records="count")
                .sort_values("weather")
            )
            w_color_map = {
                WEATHER_LABELS[1]: COLOR_ACTUAL,
                WEATHER_LABELS[2]: COLOR_BASELINE,
                WEATHER_LABELS[3]: COLOR_WARNING,
                WEATHER_LABELS[4]: COLOR_ERROR,
            }
            fig_w = px.bar(
                w_df,
                x="weather_label",
                y="mean_count",
                text=w_df.apply(
                    lambda r: f"{r['mean_count']:.1f} (n={int(r['records'])})", axis=1
                ),
                color="weather_label",
                color_discrete_map=w_color_map,
                labels={
                    "weather_label": "Weather Condition Category",
                    "mean_count": "Mean Hourly Rentals (bikes / hour)",
                },
                title="Mean Observed Demand by Weather Category (with Sample Sizes)",
            )
            fig_w.update_traces(textposition="outside", showlegend=False)
            fig_w.update_yaxes(range=[0, max(w_df["mean_count"].max() * 1.24, 50)])
            apply_plotly_standards(fig_w, height=350)
            st.plotly_chart(fig_w, use_container_width=True)

    with st.container(border=True):
        day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        heat = (
            df_ex.pivot_table(
                index="weekday", columns="hour", values="count", aggfunc="mean"
            )
            .reindex(range(7))
            .reindex(columns=range(24))
        )
        heat.index = day_names
        fig_heat = px.imshow(
            heat,
            aspect="auto",
            color_continuous_scale="Blues",
            labels={
                "x": "Hour of Day (00:00 – 23:00)",
                "y": "Day of Week",
                "color": "Mean Bikes / Hr",
            },
            title="Weekday vs. Weekend Hourly Demand Heatmap (Mean Rentals per Hour)",
        )
        fig_heat.update_xaxes(dtick=1)
        apply_plotly_standards(fig_heat, height=350)
        st.plotly_chart(fig_heat, use_container_width=True)

    col_b1, col_b2 = st.columns(2, gap="medium")
    with col_b1:
        with st.container(border=True):
            sample_scatter = df_ex.sample(min(len(df_ex), 1400), random_state=42)
            fig_temp = px.scatter(
                sample_scatter,
                x="temp",
                y="count",
                color="day_type",
                opacity=0.48,
                color_discrete_map={
                    "Working Day": COLOR_ACTUAL,
                    "Non-Working Day": COLOR_BASELINE,
                },
                labels={
                    "temp": "Ambient Temperature (°C)",
                    "count": "Observed Hourly Rentals (bikes / hour)",
                    "day_type": "Day Type",
                },
                title="Temperature vs. Observed Hourly Rentals (Sampled Records)",
            )
            apply_plotly_standards(fig_temp, height=330)
            st.plotly_chart(fig_temp, use_container_width=True)

    with col_b2:
        with st.container(border=True):
            sample_hum = df_ex.sample(min(len(df_ex), 1400), random_state=42)
            fig_hum = px.scatter(
                sample_hum,
                x="humidity",
                y="count",
                color="weather_label",
                opacity=0.48,
                color_discrete_map={
                    WEATHER_LABELS[1]: COLOR_ACTUAL,
                    WEATHER_LABELS[2]: COLOR_BASELINE,
                    WEATHER_LABELS[3]: COLOR_WARNING,
                    WEATHER_LABELS[4]: COLOR_ERROR,
                },
                labels={
                    "humidity": "Relative Humidity (%)",
                    "count": "Observed Hourly Rentals (bikes / hour)",
                    "weather_label": "Weather Category",
                },
                title="Humidity vs. Observed Hourly Rentals (Sampled Records)",
            )
            apply_plotly_standards(fig_hum, height=330)
            st.plotly_chart(fig_hum, use_container_width=True)


def render_prediction_studio(pipeline, data: dict[str, Any]) -> None:
    """Section 3: User-controlled what-if prediction studio with empirical uncertainty interval."""
    train_df: pd.DataFrame = data["train_df"]
    val_preds_df: pd.DataFrame = data["val_preds_df"]

    render_html(
        """
        <div class="cs-note-bar" style="margin-top:0;margin-bottom:0.9rem;">
          <strong>What-If Prediction Studio:</strong> Estimates city-wide hourly rentals using the saved
          <strong>Gradient Boosting (Log Target) v1.0</strong> pipeline for user-entered conditions.
          Shaded intervals reflect the empirical 10th–90th percentile residual range on held-out validation hours. Not a live weather feed.
        </div>
        """
    )

    left_col, right_col = st.columns([1.0, 1.1], gap="medium")

    with left_col:
        with st.container(border=True):
            render_html(
                """
                <h2 class="cs-section-title">Scenario Inputs</h2>
                <p class="cs-section-caption">Configure date, hour, day type, and pre-hour weather conditions.</p>
                """
            )
            d_col, h_col = st.columns(2)
            with d_col:
                selected_date = st.date_input(
                    "Target Date",
                    value=date(2012, 6, 15),
                    min_value=date(2011, 1, 1),
                    max_value=date(2030, 12, 31),
                    key="ps_date",
                )
            with h_col:
                selected_hour = st.slider(
                    "Hour of Day (0–23)", min_value=0, max_value=23, value=8, key="ps_hour"
                )

            is_weekend = selected_date.weekday() >= 5
            w_col1, w_col2, w_col3 = st.columns(3)
            with w_col1:
                holiday_flag = st.checkbox("Public Holiday", value=False, key="ps_holiday")
            with w_col2:
                auto_workday = 0 if (is_weekend or holiday_flag) else 1
                workingday_override = st.checkbox(
                    "Working Day",
                    value=bool(auto_workday),
                    help="Auto-set from weekday/holiday; toggle to simulate either case.",
                    key="ps_workingday",
                )
            with w_col3:
                inferred_season = infer_season_from_month(selected_date.month)
                season_code = st.selectbox(
                    "Season",
                    options=list(SEASON_LABELS.keys()),
                    index=inferred_season - 1,
                    format_func=lambda k: f"{k} — {SEASON_LABELS[k]}",
                    key="ps_season",
                )

            weather_code = st.selectbox(
                "Weather Category",
                options=list(WEATHER_LABELS.keys()),
                index=0,
                format_func=lambda k: f"{k} — {WEATHER_LABELS[k]}",
                key="ps_weather",
            )
            if weather_code == 4:
                st.warning(
                    "Weather category 4 has only 1 training observation (n = 1). Treat this forecast cautiously."
                )

            t_col, a_col = st.columns(2)
            with t_col:
                temp_val = st.slider(
                    "Temperature (°C)", 0.0, 42.0, 24.6, step=0.5, key="ps_temp"
                )
            with a_col:
                sync_atemp = st.checkbox(
                    "Match feels-like temp", value=False, key="ps_sync_atemp"
                )
                atemp_val = (
                    temp_val
                    if sync_atemp
                    else st.slider(
                        "Feels-Like Temp (°C)",
                        0.0,
                        46.0,
                        28.0,
                        step=0.5,
                        key="ps_atemp",
                    )
                )

            hum_col, wind_col = st.columns(2)
            with hum_col:
                humidity_val = st.slider(
                    "Relative Humidity (%)", 0, 100, 55, key="ps_humidity"
                )
            with wind_col:
                windspeed_val = st.slider(
                    "Wind Speed (km/h)", 0.0, 57.0, 12.0, step=0.5, key="ps_wind"
                )

            if selected_date.year not in (2011, 2012):
                st.caption(
                    "Training data spans 2011–2012; dates after 2012 follow the 2012 ridership level."
                )

    dt_str = datetime(
        selected_date.year, selected_date.month, selected_date.day, selected_hour, 0, 0
    ).strftime("%Y-%m-%d %H:%M:%S")
    scenario_row = {
        "datetime": dt_str,
        "season": int(season_code),
        "holiday": int(holiday_flag),
        "workingday": int(workingday_override),
        "weather": int(weather_code),
        "temp": float(temp_val),
        "atemp": float(atemp_val),
        "humidity": float(humidity_val),
        "windspeed": float(windspeed_val),
    }

    pred_count = predict_single_hour(pipeline, scenario_row)
    regime_label, regime_cls = demand_regime_tag(pred_count)
    hist_median = float(train_df["count"].median())
    hist_p95 = float(train_df["count"].quantile(0.95))
    ratio_vs_median = pred_count / hist_median if hist_median > 0 else 1.0

    val_match = val_preds_df[val_preds_df["workingday"] == int(workingday_override)]
    q10_by_hr = val_match.groupby("hour")["residual"].quantile(0.10).to_dict()
    q90_by_hr = val_match.groupby("hour")["residual"].quantile(0.90).to_dict()
    sel_low = max(0.0, pred_count + float(q10_by_hr.get(selected_hour, -35.0)))
    sel_high = max(sel_low, pred_count + float(q90_by_hr.get(selected_hour, 35.0)))

    day_rows = []
    for hr in range(24):
        r = dict(scenario_row)
        r["datetime"] = datetime(
            selected_date.year, selected_date.month, selected_date.day, hr, 0, 0
        ).strftime("%Y-%m-%d %H:%M:%S")
        day_rows.append(r)
    day_df = pd.DataFrame(day_rows)[RAW_INPUT_COLUMNS]
    day_preds = clip_predictions(pipeline.predict(day_df))
    low_band = [max(0.0, float(p) + float(q10_by_hr.get(hr, -30.0))) for hr, p in enumerate(day_preds)]
    high_band = [max(low_band[hr], float(p) + float(q90_by_hr.get(hr, 30.0))) for hr, p in enumerate(day_preds)]

    curve_df = pd.DataFrame(
        {
            "hour": list(range(24)),
            "predicted_count": day_preds,
            "low_band": low_band,
            "high_band": high_band,
        }
    )
    day_peak_hr = int(curve_df.loc[curve_df["predicted_count"].idxmax(), "hour"])
    day_peak_val = float(curve_df["predicted_count"].max())

    with right_col:
        with st.container(border=True):
            render_html(
                f"""
                <div class="cs-forecast-readout">
                  <div class="cs-section-title">Estimated Hourly Rentals</div>
                  <div class="cs-forecast-number">
                    {pred_count:,.0f} <span style="font-size:1rem;font-weight:500;color:#475569;">bikes / hour</span>
                  </div>
                  <div style="font-size:0.875rem;color:#2563eb;font-weight:600;margin-bottom:0.45rem;">
                    80% Empirical Prediction Interval: {sel_low:,.0f} – {sel_high:,.0f} bikes/hr
                  </div>
                  <div style="margin-bottom:0.45rem;">
                    <span class="cs-tag {regime_cls}">{regime_label}</span>
                    <span class="cs-tag" style="margin-left:0.35rem;">{ratio_vs_median:.2f}× historical median</span>
                  </div>
                  <div style="font-size:0.84rem;color:#475569;">
                    Timestamp: <strong>{dt_str}</strong> ({selected_date.strftime('%A')}) ·
                    Day peak: <strong>{day_peak_hr:02d}:00</strong> ({day_peak_val:,.0f}/hr) · 95th pct: {hist_p95:.0f}/hr
                  </div>
                </div>
                """
            )

            hrs = curve_df["hour"].tolist()
            fig_24 = go.Figure()
            fig_24.add_trace(
                go.Scatter(
                    x=hrs + hrs[::-1],
                    y=curve_df["high_band"].tolist() + curve_df["low_band"].tolist()[::-1],
                    fill="toself",
                    fillcolor=COLOR_UNCERTAINTY_FILL,
                    line=dict(color="rgba(255,255,255,0)"),
                    hoverinfo="skip",
                    name="80% Empirical Residual Band",
                )
            )
            fig_24.add_trace(
                go.Scatter(
                    x=hrs,
                    y=curve_df["predicted_count"],
                    mode="lines+markers",
                    name="24-Hour Predicted Demand",
                    line=dict(color=COLOR_PREDICTION, width=2.6),
                    hovertemplate="Hour %{x:02d}:00<br>Predicted: %{y:.1f} bikes/hr<extra></extra>",
                )
            )
            fig_24.add_trace(
                go.Scatter(
                    x=[selected_hour],
                    y=[pred_count],
                    mode="markers",
                    name=f"Selected ({selected_hour:02d}:00)",
                    marker=dict(color=COLOR_SELECTED, size=11, line=dict(color="#ffffff", width=2)),
                )
            )
            fig_24.update_layout(
                title=f"24-Hour Forecast Profile for {selected_date} (Fixed Entered Weather)",
                xaxis_title="Hour of Day (00:00 – 23:00)",
                yaxis_title="Predicted Rentals (bikes / hour)",
                legend=dict(orientation="h", y=1.14, x=0.5, xanchor="center"),
            )
            fig_24.update_xaxes(dtick=2)
            apply_plotly_standards(fig_24, height=340)
            st.plotly_chart(fig_24, use_container_width=True)


def render_model_intelligence(data: dict[str, Any]) -> None:
    """Section 4: Full benchmark scoreboard, overfitting diagnostics, residuals, and feature importance."""
    comp_df: pd.DataFrame = data["comparison_df"]
    ablation_df: pd.DataFrame = data["ablation_df"]
    val_preds_df: pd.DataFrame = data["val_preds_df"]
    segment_df: pd.DataFrame = data["segment_df"]
    importance_df: pd.DataFrame = data["importance_df"]
    metadata: dict[str, Any] = data["metadata"]
    winner_name = metadata["winner_model"]
    cis = compute_bootstrap_metric_cis(val_preds_df)

    with st.container(border=True):
        render_html(
            f"""
            <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:0.75rem;margin-bottom:0.6rem;">
              <div>
                <h2 class="cs-section-title">Model Evaluation &amp; Diagnostic Evidence — {winner_name}</h2>
                <p class="cs-section-caption" style="margin-bottom:0;">
                  Days 15–19 Validation: RMSLE <strong>{metadata['primary_split']['winner_val_rmsle']:.4f}</strong> (95% CI [{cis['rmsle'][0]:.4f}, {cis['rmsle'][1]:.4f}]),
                  MAE <strong>{metadata['primary_split']['winner_val_mae']:.2f}</strong>, RMSE <strong>{metadata['primary_split']['winner_val_rmse']:.2f}</strong> ·
                  Chronological Holdout: RMSLE <strong>{metadata['chronological_split']['winner_val_rmsle']:.4f}</strong>.
                </p>
              </div>
              <span class="cs-tag cs-tag-selected">Selected Model</span>
            </div>
            """
        )

        split_choice = st.radio(
            "Validation Partition:",
            options=[
                "Primary Competition Split (Days 1–14 Train / Days 15–19 Val)",
                "Chronological Robustness Check (Before vs. From 2012-07-01)",
            ],
            horizontal=True,
            key="mi_split",
        )

    split_key = (
        "competition_days_1_14_vs_15_19"
        if "Primary" in split_choice
        else "chronological_before_vs_after_2012_07_01"
    )
    split_df = comp_df[comp_df["split"] == split_key].sort_values("val_rmsle").copy()
    split_df["generalization_gap"] = (split_df["val_rmsle"] - split_df["train_rmsle"]).round(4)
    split_df["status"] = np.where(
        split_df["model"] == winner_name,
        "Selected Model",
        np.where(split_df["family"] == "Baseline", "Baseline", "Candidate"),
    )

    color_map_models = {
        "Selected Model": COLOR_SELECTED,
        "Candidate": COLOR_PREDICTION,
        "Baseline": COLOR_BASELINE,
    }

    c_chart1, c_chart2 = st.columns(2, gap="medium")
    with c_chart1:
        with st.container(border=True):
            fig_rmsle = px.bar(
                split_df,
                x="val_rmsle",
                y="model",
                color="status",
                orientation="h",
                text=split_df["val_rmsle"].map(lambda v: f"{v:.4f}"),
                color_discrete_map=color_map_models,
                labels={"val_rmsle": "Validation RMSLE (Lower is Better)", "model": ""},
                title="Validation RMSLE Across Baselines & Five Candidate Models",
            )
            fig_rmsle.update_traces(textposition="outside")
            fig_rmsle.update_yaxes(autorange="reversed")
            fig_rmsle.update_xaxes(range=[0, split_df["val_rmsle"].max() * 1.18])
            apply_plotly_standards(fig_rmsle, height=420)
            st.plotly_chart(fig_rmsle, use_container_width=True)

    with c_chart2:
        with st.container(border=True):
            fig_mae = px.bar(
                split_df,
                x="val_mae",
                y="model",
                color="status",
                orientation="h",
                text=split_df["val_mae"].map(lambda v: f"{v:.1f}"),
                color_discrete_map=color_map_models,
                labels={"val_mae": "Validation MAE (bikes / hour, Lower is Better)", "model": ""},
                title="Validation MAE Across Baselines & Five Candidate Models",
            )
            fig_mae.update_traces(textposition="outside")
            fig_mae.update_yaxes(autorange="reversed")
            fig_mae.update_xaxes(range=[0, split_df["val_mae"].max() * 1.18])
            apply_plotly_standards(fig_mae, height=420)
            st.plotly_chart(fig_mae, use_container_width=True)

    with st.container(border=True):
        render_html(
            """
            <h2 class="cs-section-title">Validation Scoreboard &amp; Generalization Gap</h2>
            <p class="cs-section-caption">Train RMSLE, Validation RMSLE, Overfitting Gap (Val − Train), MAE, RMSE, and unclipped negative prediction counts.</p>
            """
        )
        display_cols = [
            "status",
            "model",
            "target_mode",
            "train_rmsle",
            "val_rmsle",
            "generalization_gap",
            "val_mae",
            "val_rmse",
            "raw_negative_preds",
        ]
        st.dataframe(
            split_df[display_cols].rename(
                columns={
                    "status": "Role",
                    "model": "Model",
                    "target_mode": "Target Scale",
                    "train_rmsle": "Train RMSLE",
                    "val_rmsle": "Val RMSLE",
                    "generalization_gap": "Overfit Gap (Val-Train)",
                    "val_mae": "Val MAE (bikes/hr)",
                    "val_rmse": "Val RMSE (bikes/hr)",
                    "raw_negative_preds": "Raw Negative Preds",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    d1, d2 = st.columns(2, gap="medium")
    with d1:
        with st.container(border=True):
            max_axis = float(max(val_preds_df["count"].max(), val_preds_df["predicted"].max()) * 1.04)
            fig_pva = px.scatter(
                val_preds_df,
                x="count",
                y="predicted",
                opacity=0.38,
                color_discrete_sequence=[COLOR_PREDICTION],
                labels={
                    "count": "Actual Hourly Rentals (bikes / hr)",
                    "predicted": "Predicted Hourly Rentals (bikes / hr)",
                },
                title="Predicted vs. Actual (Validation Days 15–19, n = 2,860 hrs)",
            )
            fig_pva.add_trace(
                go.Scatter(
                    x=[0, max_axis],
                    y=[0, max_axis],
                    mode="lines",
                    name="Perfect Fit (y = x)",
                    line=dict(color=COLOR_ACTUAL, dash="dash", width=2),
                )
            )
            apply_plotly_standards(fig_pva, height=350)
            st.plotly_chart(fig_pva, use_container_width=True)

    with d2:
        with st.container(border=True):
            fig_res = px.histogram(
                val_preds_df,
                x="residual",
                nbins=50,
                color_discrete_sequence=[COLOR_BASELINE],
                labels={"residual": "Residual Error: Actual − Predicted (bikes / hr)"},
                title="Validation Residual Distribution",
            )
            fig_res.add_vline(x=0, line_dash="dash", line_color=COLOR_ERROR)
            apply_plotly_standards(fig_res, height=350)
            st.plotly_chart(fig_res, use_container_width=True)

    d3, d4 = st.columns(2, gap="medium")
    with d3:
        with st.container(border=True):
            seg_view = segment_df[
                segment_df["segment_group"].isin(["demand_regime", "weather"])
            ].copy()
            fig_seg = px.bar(
                seg_view,
                x="rmsle",
                y="segment",
                orientation="h",
                color="segment_group",
                text=seg_view.apply(lambda r: f"{r['rmsle']:.3f} (n={int(r['n_rows'])})", axis=1),
                color_discrete_map={"demand_regime": COLOR_PREDICTION, "weather": COLOR_WARNING},
                labels={
                    "rmsle": "Validation RMSLE (Lower is Better)",
                    "segment": "",
                    "segment_group": "Segment Group",
                },
                title="Segment Error Breakdown (Time Regime & Weather)",
            )
            fig_seg.update_traces(textposition="outside")
            fig_seg.update_yaxes(autorange="reversed")
            fig_seg.update_xaxes(range=[0, seg_view["rmsle"].max() * 1.28])
            apply_plotly_standards(fig_seg, height=350)
            st.plotly_chart(fig_seg, use_container_width=True)

    with d4:
        with st.container(border=True):
            fig_imp = px.bar(
                importance_df,
                x="importance_mean",
                y="feature",
                error_x="importance_std",
                orientation="h",
                color_discrete_sequence=[COLOR_SELECTED],
                labels={
                    "importance_mean": "Mean RMSLE Increase When Permuted",
                    "feature": "Raw Input Feature",
                },
                title="Permutation Feature Importance (Days 15–19 Validation)",
            )
            fig_imp.update_yaxes(autorange="reversed")
            apply_plotly_standards(fig_imp, height=350)
            st.plotly_chart(fig_imp, use_container_width=True)

    with st.expander("View Correlated Input Ablation (temp + atemp vs. Dropping atemp)"):
        st.caption(
            "Pearson correlation between temp and atemp is 0.985; this table compares Log-Target validation scores with and without atemp."
        )
        st.dataframe(ablation_df, use_container_width=True, hide_index=True)


def main() -> None:
    inject_restrained_css()
    data = load_dashboard_data()
    pipeline = load_saved_pipeline()

    render_header(data)

    tab_cc, tab_de, tab_ps, tab_mi = st.tabs(
        [
            "Command Center",
            "Demand Explorer",
            "Prediction Studio",
            "Model Intelligence",
        ]
    )

    with tab_cc:
        render_command_center(data)
    with tab_de:
        render_demand_explorer(data["train_df"])
    with tab_ps:
        render_prediction_studio(pipeline, data)
    with tab_mi:
        render_model_intelligence(data)


if __name__ == "__main__":
    main()
