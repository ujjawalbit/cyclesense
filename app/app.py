"""CycleSense Zentra-Inspired Analytical White-Glassmorphism Dashboard (Phases 7–8)."""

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
    page_title="CycleSense · Urban Mobility Overview",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def render_html(html: str) -> None:
    """Strip indentation and blank lines so Markdown never renders HTML as code blocks."""
    cleaned = "\n".join(line.lstrip() for line in html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def inject_zentra_glass_css() -> None:
    """Apply Zentra-inspired clean alabaster/white frosted glass UI with smooth animations."""
    render_html(
        """
        <style>
        :root {
          color-scheme: light;
          --in-oklab: ;
          --z-bg: #f5f6f8;
          --z-surface: rgba(255, 255, 255, 0.92);
          --z-surface-solid: #ffffff;
          --z-border: rgba(226, 232, 240, 0.95);
          --z-text: #111827;
          --z-text-secondary: #374151;
          --z-text-muted: #4b5563;
          --z-obsidian: #111827;
          --z-blue: #2563eb;
          --z-green: #16a34a;
          --z-magenta: #db2777;
          --z-amber: #d97706;
          --z-shadow: 0 1px 3px rgba(15, 23, 42, 0.04), 0 8px 24px rgba(15, 23, 42, 0.035);
          --z-shadow-hover: 0 6px 16px rgba(37, 99, 235, 0.08), 0 14px 30px rgba(15, 23, 42, 0.06);
        }

        @supports (background: linear-gradient(in oklab, white, black)) {
          :root {
            --in-oklab: in oklab;
          }
        }

        .stApp {
          background-color: var(--z-bg);
          background-image:
            radial-gradient(circle at 15% 0%, rgba(37, 99, 235, 0.045), transparent 36%),
            radial-gradient(circle at 88% 4%, rgba(219, 39, 119, 0.035), transparent 30%),
            linear-gradient(180deg var(--in-oklab), #f7f8fa 0%, #f1f3f6 100%);
          color: var(--z-text);
          font-size: 15px;
        }

        .block-container {
          padding-top: 1.05rem !important;
          padding-bottom: 2rem !important;
          padding-left: 1.85rem !important;
          padding-right: 1.85rem !important;
          max-width: 100% !important;
        }

        /* Smooth Entrance & Micro-Interaction Keyframes */
        @keyframes zFadeUp {
          from {
            opacity: 0;
            transform: translateY(10px);
          }
          to {
            opacity: 1;
            transform: translateY(0);
          }
        }

        @keyframes zChartSweep {
          from {
            opacity: 0;
            transform: translateY(8px);
            clip-path: inset(0 100% 0 0);
          }
          to {
            opacity: 1;
            transform: translateY(0);
            clip-path: inset(0 0 0 0);
          }
        }

        @keyframes zBarGrow {
          from {
            transform: scaleX(0);
          }
          to {
            transform: scaleX(1);
          }
        }

        /* Top Zentra-Style Brand + Navigation Strip */
        .z-topbar {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.75rem 1.25rem;
          background: var(--z-surface);
          backdrop-filter: blur(16px) saturate(150%);
          -webkit-backdrop-filter: blur(16px) saturate(150%);
          border: 1px solid var(--z-border);
          border-radius: 16px;
          padding: 0.65rem 1.15rem;
          box-shadow: var(--z-shadow);
          margin-bottom: 0.7rem;
        }

        .z-brand {
          display: inline-flex;
          align-items: center;
          gap: 0.6rem;
        }

        .z-logo-mark {
          display: inline-flex;
          align-items: center;
          justify-content: center;
          width: 32px;
          height: 32px;
          border-radius: 9px;
          background: linear-gradient(135deg var(--in-oklab), #f59e0b, #ea580c);
          color: #ffffff;
          font-size: 1rem;
          font-weight: 800;
          box-shadow: 0 3px 8px rgba(234, 88, 12, 0.25);
        }

        .z-brand-name {
          font-size: 1.08rem;
          font-weight: 800;
          color: var(--z-text);
          letter-spacing: -0.01em;
        }

        .z-brand-sub {
          font-size: 0.85rem;
          color: var(--z-text-muted);
          font-weight: 500;
        }

        .z-top-pills {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.45rem;
        }

        .z-pill {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
          padding: 0.28rem 0.72rem;
          border-radius: 999px;
          font-size: 0.82rem;
          font-weight: 600;
          background: #f8fafc;
          border: 1px solid #e2e8f0;
          color: var(--z-text-secondary);
        }

        .z-pill-dark {
          background: var(--z-obsidian);
          border-color: var(--z-obsidian);
          color: #ffffff;
        }

        .z-pill-blue {
          background: #eff6ff;
          border-color: #bfdbfe;
          color: #1e40af;
        }

        .z-pill-green {
          background: #f0fdf4;
          border-color: #bbf7d0;
          color: #166534;
        }

        /* Sub-Header Row: "Overview" + Date & Partition Selector Chips */
        .z-subbar {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 0.65rem 1rem;
          margin: 0.15rem 0 0.8rem 0;
        }

        .z-overview-title {
          display: flex;
          align-items: center;
          gap: 0.6rem;
        }

        .z-overview-h1 {
          font-size: 1.7rem;
          font-weight: 700;
          color: var(--z-text);
          margin: 0;
          letter-spacing: -0.02em;
          line-height: 1.15;
        }

        .z-version-chip {
          display: inline-flex;
          align-items: center;
          gap: 0.3rem;
          padding: 0.22rem 0.62rem;
          border-radius: 999px;
          background: #ffffff;
          border: 1px solid #e5e7eb;
          font-size: 0.8rem;
          font-weight: 600;
          color: var(--z-text-muted);
          box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }

        .z-date-strip {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.45rem;
          font-size: 0.84rem;
          color: var(--z-text-muted);
        }

        .z-date-chip {
          display: inline-flex;
          align-items: center;
          gap: 0.38rem;
          padding: 0.34rem 0.78rem;
          border-radius: 10px;
          background: #ffffff;
          border: 1px solid #e5e7eb;
          color: var(--z-text);
          font-weight: 600;
          box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }

        /* Zentra-Style Navigation Pill Bar */
        div[data-testid="stTabs"] [data-baseweb="tab-list"] {
          gap: 0.3rem;
          background: #ffffff;
          padding: 0.32rem;
          border-radius: 14px;
          border: 1px solid var(--z-border);
          box-shadow: var(--z-shadow);
          width: fit-content;
          margin-bottom: 0.95rem;
        }

        div[data-testid="stTabs"] button[role="tab"],
        div[data-testid="stTabs"] [data-baseweb="tab"] {
          border-radius: 10px !important;
          padding: 0.5rem 1.25rem !important;
          min-height: 38px !important;
          font-size: 0.94rem !important;
          font-weight: 600 !important;
          color: var(--z-text-muted) !important;
          background: transparent !important;
          border: none !important;
          transition: background-color 0.2s ease, color 0.2s ease, transform 0.15s ease;
        }

        div[data-testid="stTabs"] button[role="tab"]:hover {
          background: #f3f4f6 !important;
          color: var(--z-text) !important;
        }

        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"],
        div[data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] {
          background: var(--z-obsidian) !important;
          color: #ffffff !important;
          border-radius: 10px !important;
          box-shadow: 0 3px 10px rgba(17, 24, 39, 0.18) !important;
        }

        div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
        div[data-testid="stTabs"] [data-baseweb="tab-border"] {
          display: none !important;
        }

        /* 4-Column Zentra Bento KPI Cards with Striped Progress Indicators */
        .z-kpi-grid {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(255px, 1fr));
          gap: 0.95rem;
          margin-bottom: 0.95rem;
        }

        .z-kpi-card {
          background: var(--z-surface);
          backdrop-filter: blur(18px) saturate(160%);
          -webkit-backdrop-filter: blur(18px) saturate(160%);
          border: 1px solid var(--z-border);
          border-radius: 18px;
          padding: 1.05rem 1.2rem;
          box-shadow: var(--z-shadow), inset 0 1px 0 rgba(255, 255, 255, 0.95);
          min-width: 0;
        }

        .z-kpi-head {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          margin-bottom: 0.35rem;
        }

        .z-kpi-title {
          font-size: 0.9rem;
          font-weight: 700;
          color: var(--z-text);
        }

        .z-kpi-delta {
          display: inline-flex;
          align-items: center;
          gap: 0.2rem;
          padding: 0.16rem 0.5rem;
          border-radius: 999px;
          font-size: 0.76rem;
          font-weight: 700;
          background: #dcfce7;
          color: #15803d;
        }

        .z-kpi-delta-blue {
          background: #dbeafe;
          color: #1d4ed8;
        }

        .z-kpi-val-row {
          display: flex;
          align-items: baseline;
          gap: 0.45rem;
          margin-bottom: 0.35rem;
        }

        .z-kpi-val {
          font-size: 1.95rem;
          font-weight: 700;
          letter-spacing: -0.02em;
          color: var(--z-text);
          line-height: 1.1;
        }

        .z-kpi-unit {
          font-size: 0.92rem;
          font-weight: 600;
          color: var(--z-text-muted);
        }

        .z-kpi-ci {
          font-size: 0.83rem;
          font-weight: 600;
          color: var(--z-blue);
          margin-bottom: 0.45rem;
        }

        /* Zentra-Signature Diagonal Striped Progress Bar */
        .z-stripe-track {
          width: 100%;
          height: 8px;
          border-radius: 999px;
          background: #f1f5f9;
          overflow: clip;
          margin-bottom: 0.48rem;
        }

        .z-stripe-fill {
          height: 100%;
          border-radius: 999px;
          transform-origin: left center;
        }

        .z-stripe-green {
          background: repeating-linear-gradient(
            -45deg,
            #22c55e,
            #22c55e 4px,
            #4ade80 4px,
            #4ade80 7px
          );
        }

        .z-stripe-blue {
          background: repeating-linear-gradient(
            -45deg,
            #2563eb,
            #2563eb 4px,
            #60a5fa 4px,
            #60a5fa 7px
          );
        }

        .z-stripe-magenta {
          background: repeating-linear-gradient(
            -45deg,
            #db2777,
            #db2777 4px,
            #f472b6 4px,
            #f472b6 7px
          );
        }

        .z-stripe-amber {
          background: repeating-linear-gradient(
            -45deg,
            #d97706,
            #d97706 4px,
            #fbbf24 4px,
            #fbbf24 7px
          );
        }

        .z-kpi-desc {
          font-size: 0.83rem;
          color: var(--z-text-muted);
          line-height: 1.42;
        }

        /* White Glass Bento Cards wrapping Streamlit containers */
        div[data-testid="stVerticalBlockBorderWrapper"] {
          background: var(--z-surface);
          backdrop-filter: blur(18px) saturate(160%);
          -webkit-backdrop-filter: blur(18px) saturate(160%);
          border: 1px solid var(--z-border) !important;
          border-radius: 20px !important;
          box-shadow: var(--z-shadow), inset 0 1px 0 rgba(255, 255, 255, 0.95);
          padding: 1.1rem 1.3rem !important;
        }

        .z-card-title {
          font-size: 1.08rem;
          font-weight: 700;
          color: var(--z-text);
          margin: 0 0 0.25rem 0;
        }

        .z-card-sub {
          font-size: 0.88rem;
          color: var(--z-text-secondary);
          margin: 0 0 0.7rem 0;
          line-height: 1.45;
        }

        /* Zentra Bottom Frosted Blue Exploration Strip */
        .z-frosted-footer {
          background: linear-gradient(
            180deg var(--in-oklab),
            rgba(239, 246, 255, 0.65) 0%,
            rgba(219, 234, 254, 0.86) 100%
          );
          backdrop-filter: blur(14px);
          border: 1px solid #bfdbfe;
          border-radius: 14px;
          padding: 0.82rem 1.05rem;
          margin-top: 0.55rem;
          font-size: 0.88rem;
          color: #1e293b;
          line-height: 1.5;
        }

        .z-inline-tag {
          display: inline-block;
          padding: 0.08rem 0.45rem;
          border-radius: 6px;
          font-size: 0.82rem;
          font-weight: 700;
          background: #ffedd5;
          color: #9a3412;
          border: 1px solid #fed7aa;
        }

        .z-inline-tag-blue {
          background: #dbeafe;
          color: #1e40af;
          border-color: #bfdbfe;
        }

        /* Zentra Gradient Glass Insights Banner inside Governance Card */
        .z-glass-insight-box {
          position: relative;
          border-radius: 16px;
          padding: 0.95rem 1.15rem;
          margin-bottom: 0.85rem;
          overflow: clip;
          background:
            radial-gradient(circle at 85% 20%, rgba(251, 191, 36, 0.28), transparent 45%),
            linear-gradient(125deg var(--in-oklab), rgba(59, 130, 246, 0.16) 0%, rgba(147, 197, 253, 0.24) 55%, rgba(253, 230, 138, 0.26) 100%);
          border: 1px solid rgba(147, 197, 253, 0.65);
          box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.85);
        }

        .z-gov-table {
          width: 100%;
          border-collapse: collapse;
          font-size: 0.87rem;
          color: var(--z-text);
        }

        .z-gov-table th,
        .z-gov-table td {
          text-align: left;
          padding: 0.5rem 0.65rem;
          border-bottom: 1px solid #e5e7eb;
          vertical-align: top;
          line-height: 1.42;
        }

        .z-gov-table th {
          width: 31%;
          font-weight: 700;
          color: var(--z-text-secondary);
          background: rgba(249, 250, 251, 0.85);
        }

        .cs-badge {
          display: inline-flex;
          align-items: center;
          gap: 0.32rem;
          padding: 0.25rem 0.7rem;
          border-radius: 999px;
          font-size: 0.82rem;
          font-weight: 700;
          border: 1px solid #bfdbfe;
          background: #eff6ff;
          color: #1e40af;
        }

        .cs-badge-emerald { border-color: #bbf7d0; background: #f0fdf4; color: #166534; }
        .cs-badge-violet { border-color: #fbcfe8; background: #fdf2f8; color: #9d174d; }
        .cs-badge-amber { border-color: #fde68a; background: #fffbeb; color: #92400e; }

        /* Enable Smooth Entrance & Chart Reveal Animations only when motion is allowed */
        @media (prefers-reduced-motion: no-preference) {
          .z-kpi-card {
            animation: zFadeUp 0.52s cubic-bezier(0.22, 1, 0.36, 1) both;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
          }
          .z-kpi-card:nth-child(2) { animation-delay: 0.06s; }
          .z-kpi-card:nth-child(3) { animation-delay: 0.12s; }
          .z-kpi-card:nth-child(4) { animation-delay: 0.18s; }
          .z-kpi-card:hover {
            transform: translateY(-2px);
            box-shadow: var(--z-shadow-hover);
          }

          div[data-testid="stVerticalBlockBorderWrapper"] {
            animation: zFadeUp 0.55s cubic-bezier(0.22, 1, 0.36, 1) both;
            transition: box-shadow 0.22s ease;
          }
          div[data-testid="stVerticalBlockBorderWrapper"]:hover {
            box-shadow: var(--z-shadow-hover);
          }

          div[data-testid="stPlotlyChart"] .js-plotly-plot {
            animation: zChartSweep 0.78s cubic-bezier(0.22, 1, 0.36, 1) both;
          }

          .z-stripe-fill {
            animation: zBarGrow 0.9s cubic-bezier(0.22, 1, 0.36, 1) both;
          }
        }

        @media (forced-colors: active) {
          .z-topbar,
          .z-kpi-card,
          .z-frosted-footer,
          .z-glass-insight-box,
          div[data-testid="stVerticalBlockBorderWrapper"] {
            border: 1px solid CanvasText !important;
            background: Canvas !important;
            color: CanvasText !important;
            box-shadow: none !important;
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


def apply_zentra_plotly_theme(fig: go.Figure, height: int = 420) -> go.Figure:
    """Apply clean Zentra typography, gridlines, and smooth transition animations to every chart."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.65)",
        font=dict(color="#111827", size=13),
        title_font=dict(color="#111827", size=15),
        margin=dict(l=48, r=24, t=54, b=48),
        uirevision="cyclesense-ui",
        transition=dict(duration=700, easing="cubic-in-out"),
        legend=dict(
            bgcolor="rgba(255,255,255,0.92)",
            bordercolor="rgba(226,232,240,0.9)",
            borderwidth=1,
            font=dict(size=12.5, color="#111827"),
        ),
        hoverlabel=dict(bgcolor="#ffffff", font_color="#111827", font_size=13),
    )
    fig.update_xaxes(
        gridcolor="rgba(226, 232, 240, 0.65)",
        title_font=dict(size=13.5, color="#374151"),
        tickfont=dict(size=12.5, color="#4b5563"),
        zeroline=False,
    )
    fig.update_yaxes(
        gridcolor="rgba(226, 232, 240, 0.65)",
        title_font=dict(size=13.5, color="#374151"),
        tickfont=dict(size=12.5, color="#4b5563"),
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


def demand_regime_badge(predicted_count: float) -> tuple[str, str]:
    """Return icon + label + CSS badge class without relying on color alone."""
    if predicted_count >= 400:
        return "🔥 Peak Demand (>= 400/hr)", "cs-badge-violet"
    if predicted_count >= 250:
        return "📈 High Demand (250–399/hr)", "cs-badge"
    if predicted_count >= 100:
        return "🚲 Moderate Demand (100–249/hr)", "cs-badge-emerald"
    return "🌙 Low Demand (< 100/hr)", "cs-badge-amber"


def predict_single_hour(pipeline, row_dict: dict[str, Any]) -> float:
    """Run the saved pipeline on a single raw input dictionary and clip at zero."""
    df_row = pd.DataFrame([row_dict])[RAW_INPUT_COLUMNS]
    return float(clip_predictions(pipeline.predict(df_row))[0])


def render_zentra_header(data: dict[str, Any]) -> None:
    """Render clean Zentra-inspired top brand strip and analytical overview sub-bar."""
    metadata: dict[str, Any] = data["metadata"]
    audit: dict[str, Any] = data["audit"]
    sk_ver = getattr(sklearn, "__version__", "1.6.1")
    prim = metadata["primary_split"]

    render_html(
        f"""
        <div class="z-topbar">
          <div class="z-brand">
            <span class="z-logo-mark">🚲</span>
            <span class="z-brand-name">CycleSense</span>
            <span class="z-brand-sub">· Hourly City-Wide Bike-Share Demand Forecasting</span>
          </div>
          <div class="z-top-pills">
            <span class="z-pill z-pill-dark">Model: {metadata['winner_model']}</span>
            <span class="z-pill z-pill-blue">Pipeline v1.0 · scikit-learn {sk_ver}</span>
            <span class="z-pill z-pill-green">Capital Bikeshare D.C. ({audit['date_ranges']['train_start'][:10]} – {audit['date_ranges']['train_end'][:10]})</span>
          </div>
        </div>

        <div class="z-subbar">
          <div class="z-overview-title">
            <h1 class="z-overview-h1">Model &amp; Demand Overview</h1>
            <span class="z-version-chip">🔗 Leakage-Safe Pipeline · Final Refit {metadata['final_training_rows']:,} hrs</span>
          </div>
          <div class="z-date-strip">
            <span class="z-date-chip">Train: {prim['train_rows']:,} hrs (Days 1–14)</span>
            <span>compared to</span>
            <span class="z-date-chip">Validation: {prim['val_rows']:,} hrs (Days 15–19)</span>
            <span class="z-date-chip">Test Horizon: {metadata['test_prediction_rows']:,} hrs (Labels Hidden)</span>
          </div>
        </div>
        """
    )


def render_sidebar(metadata: dict[str, Any], audit: dict[str, Any]) -> None:
    """Compact optional sidebar with leakage & scope guardrails."""
    with st.sidebar:
        st.markdown("#### Governance & Scope")
        st.info(
            f"**Selected Model:** {metadata['winner_model']}\n\n"
            f"**Artifact:** `models/cyclesense_pipeline.joblib`\n\n"
            f"**Final Refit:** All {metadata['final_training_rows']:,} labelled hours"
        )
        st.caption(
            "• City-wide hourly rental count (`count`) only — no station IDs.\n"
            "• `casual` & `registered` excluded to prevent target leakage.\n"
            "• `test.csv` labels are hidden; evaluation metrics come strictly from held-out validation splits.\n"
            f"• Weather code 4 has only {audit['weather_counts']['train'].get('4', 1)} training row."
        )


def render_command_center(data: dict[str, Any]) -> None:
    """Section 1: High-rigor ML summary, Actual-vs-Predicted Hourly Uncertainty Chart, Overfitting & Governance."""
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

    # Tier 1: 4 Contextual KPI Cards with Zentra Striped Progress Bars
    bar_rmsle_pct = max(12, min(100, int(round(100 - (val_rmsle / 1.52) * 100))))
    bar_mae_pct = max(12, min(100, int(round(100 - (prim_split["winner_val_mae"] / 142.9) * 100))))
    bar_gap_pct = max(12, min(100, int(round((1 - (gen_gap / 0.25)) * 100))))
    bar_chrono_pct = max(12, min(100, int(round(100 - (chrono_split["winner_val_rmsle"] / 1.36) * 100))))

    render_html(
        f"""
        <div class="z-kpi-grid">
          <div class="z-kpi-card">
            <div class="z-kpi-head">
              <span class="z-kpi-title">Validation RMSLE (Primary Metric)</span>
              <span class="z-kpi-delta">▼ -{rmsle_impr_pct:.1f}% vs Base</span>
            </div>
            <div class="z-kpi-val-row">
              <span class="z-kpi-val">{val_rmsle:.4f}</span>
              <span class="z-kpi-unit">log error</span>
            </div>
            <div class="z-kpi-ci">95% Bootstrap CI: [{cis['rmsle'][0]:.4f}, {cis['rmsle'][1]:.4f}]</div>
            <div class="z-stripe-track"><div class="z-stripe-fill z-stripe-green" style="width:{bar_rmsle_pct}%;"></div></div>
            <div class="z-kpi-desc">
              Held-out Days 15–19 (n={prim_split['val_rows']:,} hrs). Outperforms Hour×WorkingDay baseline ({float(time_base_row['val_rmsle']):.4f}).
            </div>
          </div>

          <div class="z-kpi-card">
            <div class="z-kpi-head">
              <span class="z-kpi-title">Mean Absolute Error (MAE / RMSE)</span>
              <span class="z-kpi-delta z-kpi-delta-blue">0 Neg Preds</span>
            </div>
            <div class="z-kpi-val-row">
              <span class="z-kpi-val">{prim_split['winner_val_mae']:.2f}</span>
              <span class="z-kpi-unit">bikes / hr</span>
            </div>
            <div class="z-kpi-ci">MAE 95% CI: [{cis['mae'][0]:.2f}, {cis['mae'][1]:.2f}] · RMSE: {prim_split['winner_val_rmse']:.2f}</div>
            <div class="z-stripe-track"><div class="z-stripe-fill z-stripe-blue" style="width:{bar_mae_pct}%;"></div></div>
            <div class="z-kpi-desc">
              Average forecast deviation ±{prim_split['winner_val_mae']:.1f} bikes/hr on Days 15–19 (RMSE 95% CI: [{cis['rmse'][0]:.1f}, {cis['rmse'][1]:.1f}]).
            </div>
          </div>

          <div class="z-kpi-card">
            <div class="z-kpi-head">
              <span class="z-kpi-title">Overfitting Check (Train vs. Val Gap)</span>
              <span class="z-kpi-delta">Balanced Fit</span>
            </div>
            <div class="z-kpi-val-row">
              <span class="z-kpi-val">+{gen_gap:.4f}</span>
              <span class="z-kpi-unit">RMSLE gap</span>
            </div>
            <div class="z-kpi-ci">Train: {train_rmsle:.4f} → Validation: {val_rmsle:.4f}</div>
            <div class="z-stripe-track"><div class="z-stripe-fill z-stripe-magenta" style="width:{bar_gap_pct}%;"></div></div>
            <div class="z-kpi-desc">
              Tighter generalization than Random Forest (+{rf_gap:.4f}; train 0.1554 vs. val 0.3235) and avoids Linear underfitting (0.8155).
            </div>
          </div>

          <div class="z-kpi-card">
            <div class="z-kpi-head">
              <span class="z-kpi-title">Chronological Stability &amp; Test Horizon</span>
              <span class="z-kpi-delta z-kpi-delta-blue">#1 Future Split</span>
            </div>
            <div class="z-kpi-val-row">
              <span class="z-kpi-val">{chrono_split['winner_val_rmsle']:.4f}</span>
              <span class="z-kpi-unit">future RMSLE</span>
            </div>
            <div class="z-kpi-ci">Jul–Dec 2012 Holdout (n={chrono_split['val_rows']:,} hrs)</div>
            <div class="z-stripe-track"><div class="z-stripe-fill z-stripe-amber" style="width:{bar_chrono_pct}%;"></div></div>
            <div class="z-kpi-desc">
              Remains #1 forward in time (MAE {chrono_split['winner_val_mae']:.1f}). Final pipeline refit on {metadata['final_training_rows']:,} rows for {metadata['test_prediction_rows']:,} test hours.
            </div>
          </div>
        </div>
        """
    )

    # Tier 2: Hero Analytical Chart — Actual vs Predicted Hourly Demand with Uncertainty & Day-Type Comparison
    with st.container(border=True):
        render_html(
            """
            <h3 class="z-card-title">Held-Out Validation: Actual vs. Predicted Hourly Demand &amp; Forecast Uncertainty</h3>
            <p class="z-card-sub">
              Side-by-side comparison across <strong>Working Days (n = 1,900 hrs)</strong> and <strong>Non-Working Days (n = 960 hrs)</strong> on held-out Days 15–19 of each month
              (<strong>2011-01-15 to 2012-12-19</strong>, n = 2,860 validation hours). Optionally overlay the unlabelled out-of-sample test forecast horizon (Days 20–end, n = 6,493 hrs).
            </p>
            """
        )

        ctrl_1, ctrl_2 = st.columns([1.4, 1.0])
        with ctrl_1:
            band_mode = st.radio(
                "Uncertainty Interval Displayed Around Predicted Demand:",
                options=[
                    "95% Confidence Interval of Hourly Mean (±1.96 × SE)",
                    "80% Individual-Hour Empirical Prediction Band (P10–P90 Residuals)",
                ],
                horizontal=True,
                key="cc_band_mode",
            )
        with ctrl_2:
            show_test_horizon = st.checkbox(
                "Overlay Out-of-Sample Test Forecast Horizon (Days 20–End, n = 6,493 unlabelled hrs)",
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
            else "80% Empirical Prediction Band"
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
                    fillcolor="rgba(37, 99, 235, 0.16)",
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
                    line=dict(color="#111827", width=2.8),
                    marker=dict(size=6, color="#111827"),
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
                    line=dict(color="#2563eb", width=2.6, dash="dash"),
                    marker=dict(size=6, symbol="diamond", color="#2563eb"),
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
                        name="Out-of-Sample Test Forecast (Days 20–End, Unlabelled)",
                        line=dict(color="#db2777", width=2.1, dash="dot"),
                        hovertemplate="Hour %{x:02d}:00<br>Test Forecast Mean: %{y:.1f} bikes/hr<extra></extra>",
                        showlegend=show_leg,
                    ),
                    row=1,
                    col=col_idx,
                )

        w_8 = work_val_summary.loc[work_val_summary["hour"] == 8].iloc[0]
        w_17 = work_val_summary.loc[work_val_summary["hour"] == 17].iloc[0]
        nw_13 = nonwork_val_summary.loc[nonwork_val_summary["hour"] == 13].iloc[0]

        fig_main.add_annotation(
            x=8,
            y=float(w_8["actual_mean"]),
            text=f"Morning Peak (8 AM)<br>Act {w_8['actual_mean']:.0f} vs Pred {w_8['pred_mean']:.0f}",
            showarrow=True,
            arrowhead=2,
            ax=-36,
            ay=-44,
            bgcolor="rgba(255,255,255,0.95)",
            bordercolor="#bfdbfe",
            font=dict(size=11.5, color="#111827"),
            row=1,
            col=1,
        )
        fig_main.add_annotation(
            x=17,
            y=float(w_17["actual_mean"]),
            text=f"Evening Peak (5 PM)<br>Act {w_17['actual_mean']:.0f} vs Pred {w_17['pred_mean']:.0f}",
            showarrow=True,
            arrowhead=2,
            ax=22,
            ay=-44,
            bgcolor="rgba(255,255,255,0.95)",
            bordercolor="#bfdbfe",
            font=dict(size=11.5, color="#111827"),
            row=1,
            col=1,
        )
        fig_main.add_annotation(
            x=13,
            y=float(nw_13["actual_mean"]),
            text=f"Afternoon Leisure Peak (1 PM)<br>Act {nw_13['actual_mean']:.0f} vs Pred {nw_13['pred_mean']:.0f}",
            showarrow=True,
            arrowhead=2,
            ax=0,
            ay=-48,
            bgcolor="rgba(255,255,255,0.95)",
            bordercolor="#fbcfe8",
            font=dict(size=11.5, color="#111827"),
            row=1,
            col=2,
        )

        max_y_plot = max(
            float(work_val_summary["band_high"].max()),
            float(work_val_summary["actual_mean"].max()),
            float(nonwork_val_summary["band_high"].max()),
        )
        fig_main.update_xaxes(
            title_text="Hour of Day (00:00 – 23:00)", dtick=2, row=1, col=1
        )
        fig_main.update_xaxes(
            title_text="Hour of Day (00:00 – 23:00)", dtick=2, row=1, col=2
        )
        fig_main.update_yaxes(
            title_text="Mean Hourly Bike Rentals (bikes / hour)",
            range=[0, max_y_plot * 1.18],
            row=1,
            col=1,
        )
        apply_zentra_plotly_theme(fig_main, height=475)
        fig_main.update_layout(
            margin=dict(l=54, r=24, t=92, b=54),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.10,
                xanchor="center",
                x=0.5,
            ),
        )
        st.plotly_chart(fig_main, use_container_width=True)

        render_html(
            """
            <div class="z-frosted-footer">
              <strong>✨ Analytical Takeaway:</strong> Solid charcoal curves trace observed actual rentals on held-out Days 15–19 (2011–2012), while dashed cobalt curves and shaded uncertainty ribbons show Gradient Boosting predictions.
              Working days peak sharply at <span class="z-inline-tag">/08:00 Peak (500 act / 471 pred)</span> and <span class="z-inline-tag">/17:00 Peak (534 act / 520 pred)</span>,
              whereas non-working days curve smoothly around <span class="z-inline-tag z-inline-tag-blue">/13:00 Leisure (388 act / 368 pred)</span>.
              Magenta dotted lines show mean forecasts across the <span class="z-inline-tag z-inline-tag-blue">/6,493 Unlabelled Test Hours (Days 20–End)</span>.
            </div>
            """
        )

    # Tier 3: Two Balanced Analytical & Governance Cards
    col_l, col_r = st.columns([1.15, 1.0], gap="medium")

    with col_l:
        with st.container(border=True):
            render_html(
                """
                <h3 class="z-card-title">Model Selection &amp; Overfitting / Underfitting Diagnostic</h3>
                <p class="z-card-sub">
                  Comparison of <strong>Training RMSLE</strong> vs. <strong>Held-Out Validation RMSLE</strong> across both baselines and all five regression algorithms.
                  Large gaps indicate overfitting; high error on both indicates underfitting.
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

            fig_ov = go.Figure()
            fig_ov.add_trace(
                go.Bar(
                    y=sub_diag["model"],
                    x=sub_diag["train_rmsle"],
                    name="Train RMSLE (In-Sample)",
                    orientation="h",
                    marker_color="#cbd5e1",
                    hovertemplate="%{y}<br>Train RMSLE: %{x:.4f}<extra></extra>",
                )
            )
            fig_ov.add_trace(
                go.Bar(
                    y=sub_diag["model"],
                    x=sub_diag["val_rmsle"],
                    name="Validation RMSLE (Held-Out)",
                    orientation="h",
                    marker_color=[
                        "#16a34a" if m == metadata["winner_model"] else "#2563eb"
                        for m in sub_diag["model"]
                    ],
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
            apply_zentra_plotly_theme(fig_ov, height=405)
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
                <h3 class="z-card-title">Model Provenance, Data Splits &amp; Selection Justification</h3>
                <div class="z-glass-insight-box">
                  <div style="font-size:0.78rem;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;color:#1e40af;margin-bottom:0.2rem;">💡 Selection Insight</div>
                  <div style="font-size:1.25rem;font-weight:800;color:#111827;margin-bottom:0.2rem;">
                    Gradient Boosting (Log Target) — 0.3060 RMSLE
                  </div>
                  <div style="font-size:0.86rem;color:#1f2937;line-height:1.45;">
                    Outperforms the Hour×WorkingDay baseline by <strong>{rmsle_impr_pct:.1f}%</strong> (95% CI [{cis['rmsle'][0]:.4f}, {cis['rmsle'][1]:.4f}]) and holds #1 rank forward in time ({chrono_split['winner_val_rmsle']:.4f} RMSLE) with zero negative predictions.
                  </div>
                </div>
                <table class="z-gov-table">
                  <tr>
                    <th>Selected Model &amp; Version</th>
                    <td><strong>GradientBoostingRegressor</strong> with <code>log1p(count)</code> target transform (<code>TransformedTargetRegressor</code>), 300 trees, depth 5, lr 0.05 · Pipeline <strong>v1.0</strong> (<code>scikit-learn 1.6.1</code>).</td>
                  </tr>
                  <tr>
                    <th>Training Dataset</th>
                    <td><code>data/train.csv</code> · {audit['shapes']['train'][0]:,} labelled hours ({audit['date_ranges']['train_start'][:10]} to {audit['date_ranges']['train_end'][:10]}). Primary validation trained on Days 1–14 (<strong>{prim_split['train_rows']:,} hrs</strong>); final model refit on all {metadata['final_training_rows']:,} hrs.</td>
                  </tr>
                  <tr>
                    <th>Validation Datasets</th>
                    <td><strong>Primary:</strong> Days 15–19 of each month (<strong>{prim_split['val_rows']:,} hrs</strong>).<br/><strong>Chronological:</strong> Jul–Dec 2012 holdout (<strong>{chrono_split['val_rows']:,} hrs</strong>) trained on Jan 2011–Jun 2012 (8,151 hrs).</td>
                  </tr>
                  <tr>
                    <th>Test Dataset (Hidden)</th>
                    <td><code>data/test.csv</code> · Days 20–month-end (<strong>{metadata['test_prediction_rows']:,} hrs</strong>). Ground-truth labels are hidden; used strictly for out-of-sample submission forecasts (mean {metadata['test_prediction_summary']['mean']:.1f}, range {metadata['test_prediction_summary']['min']:.1f}–{metadata['test_prediction_summary']['max']:.1f}).</td>
                  </tr>
                  <tr>
                    <th>Baseline Definitions</th>
                    <td><strong>Time-Aware Baseline:</strong> Historical training mean grouped by <code>(hour, workingday)</code> (Val RMSLE <strong>0.5738</strong>, MAE 70.84).<br/><strong>Global Mean Baseline:</strong> Constant training mean (Val RMSLE 1.5237, MAE 142.90).</td>
                  </tr>
                  <tr>
                    <th>Leakage Controls</th>
                    <td><code>casual</code>, <code>registered</code>, and <code>count</code> are strictly excluded from predictors <code>X</code>. Preprocessors fit exclusively on training partitions.</td>
                  </tr>
                </table>
                """
            )


def render_demand_explorer(train_df: pd.DataFrame) -> None:
    """Section 2: Interactive exploration of calendar, seasonal, and weather patterns."""
    with st.container(border=True):
        render_html(
            """
            <h3 class="z-card-title">Historical Demand Explorer (Capital Bikeshare Training Data, 2011–2012, n = 10,886 hrs)</h3>
            <p class="z-card-sub">Filter historical hourly observations across year, season, weather condition, and day type.</p>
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
                color_discrete_map={"2011": "#cbd5e1", "2012": "#2563eb"},
                category_orders={"Month": list(month_names.values())},
                labels={"count": "Mean Hourly Rentals (bikes / hour)"},
                title="Monthly Mean Demand by Year (2011 vs. 2012 Ridership Growth)",
            )
            apply_zentra_plotly_theme(fig_month, height=360)
            st.plotly_chart(fig_month, use_container_width=True)

    with col_right:
        with st.container(border=True):
            w_df = (
                df_ex.groupby(["weather", "weather_label"], as_index=False)["count"]
                .agg(mean_count="mean", records="count")
                .sort_values("weather")
            )
            fig_w = px.bar(
                w_df,
                x="weather_label",
                y="mean_count",
                text=w_df.apply(
                    lambda r: f"{r['mean_count']:.1f} (n={int(r['records'])})", axis=1
                ),
                color="weather_label",
                color_discrete_sequence=["#16a34a", "#2563eb", "#db2777", "#d97706"],
                labels={
                    "weather_label": "Weather Condition Category",
                    "mean_count": "Mean Hourly Rentals (bikes / hour)",
                },
                title="Mean Demand by Weather Category (with Sample Sizes)",
            )
            fig_w.update_traces(textposition="outside", showlegend=False)
            fig_w.update_yaxes(range=[0, max(w_df["mean_count"].max() * 1.24, 50)])
            apply_zentra_plotly_theme(fig_w, height=360)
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
        apply_zentra_plotly_theme(fig_heat, height=360)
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
                opacity=0.5,
                color_discrete_map={
                    "Working Day": "#2563eb",
                    "Non-Working Day": "#16a34a",
                },
                labels={
                    "temp": "Ambient Temperature (°C)",
                    "count": "Hourly Rentals (bikes / hour)",
                    "day_type": "Day Type",
                },
                title="Temperature vs. Hourly Rentals (Sampled Historical Hours)",
            )
            apply_zentra_plotly_theme(fig_temp, height=340)
            st.plotly_chart(fig_temp, use_container_width=True)

    with col_b2:
        with st.container(border=True):
            sample_hum = df_ex.sample(min(len(df_ex), 1400), random_state=42)
            fig_hum = px.scatter(
                sample_hum,
                x="humidity",
                y="count",
                color="weather_label",
                opacity=0.5,
                color_discrete_sequence=["#16a34a", "#2563eb", "#db2777", "#d97706"],
                labels={
                    "humidity": "Relative Humidity (%)",
                    "count": "Hourly Rentals (bikes / hour)",
                    "weather_label": "Weather Category",
                },
                title="Humidity vs. Hourly Rentals (Sampled Historical Hours)",
            )
            apply_zentra_plotly_theme(fig_hum, height=340)
            st.plotly_chart(fig_hum, use_container_width=True)


def render_prediction_studio(pipeline, data: dict[str, Any]) -> None:
    """Section 3: User-controlled what-if prediction studio with empirical uncertainty interval."""
    train_df: pd.DataFrame = data["train_df"]
    val_preds_df: pd.DataFrame = data["val_preds_df"]

    render_html(
        """
        <div class="z-frosted-footer" style="margin-top:0;margin-bottom:0.95rem;">
          <strong>What-If Prediction Studio (User-Controlled Conditions):</strong> Estimates city-wide hourly rentals using our saved
          <span class="z-inline-tag z-inline-tag-blue">Gradient Boosting (Log Target) v1.0</span> pipeline for the conditions you enter below.
          Shaded uncertainty reflects the empirical 10th–90th percentile residual range observed on held-out validation data. Not a live weather feed.
        </div>
        """
    )

    left_col, right_col = st.columns([1.05, 1.05], gap="medium")

    with left_col:
        with st.container(border=True):
            render_html(
                """
                <h3 class="z-card-title">Scenario Parameters</h3>
                <p class="z-card-sub">Specify calendar timing and pre-hour weather conditions.</p>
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
                    help="Auto-set from weekday/holiday; toggle to test custom day types.",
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
                st.info(
                    "Caution: Weather category 4 has only 1 historical training record (n=1). Treat this estimate cautiously."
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
                    "Note: Training data covers 2011–2012; dates after 2012 follow the 2012 ridership regime."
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
    badge_text, badge_cls = demand_regime_badge(pred_count)
    hist_median = float(train_df["count"].median())
    hist_p95 = float(train_df["count"].quantile(0.95))
    ratio_vs_median = pred_count / hist_median if hist_median > 0 else 1.0

    val_match = val_preds_df[val_preds_df["workingday"] == int(workingday_override)]
    q10_by_hr = val_match.groupby("hour")["residual"].quantile(0.10).to_dict()
    q90_by_hr = val_match.groupby("hour")["residual"].quantile(0.90).to_dict()
    sel_low = max(0.0, pred_count + float(q10_by_hr.get(selected_hour, -35.0)))
    sel_high = max(sel_low, pred_count + float(q90_by_hr.get(selected_hour, 35.0)))
    capacity_pct = max(8, min(100, int(round((pred_count / max(hist_p95, 1.0)) * 100))))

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
                <h3 class="z-card-title">Forecast Output &amp; Uncertainty Band</h3>
                <div class="z-glass-insight-box">
                  <div style="font-size:0.82rem;font-weight:700;color:#1e40af;text-transform:uppercase;letter-spacing:0.05em;">Gradient Boosting (Log Target) Prediction</div>
                  <div style="font-size:2.55rem;font-weight:800;color:#111827;line-height:1.1;margin:0.25rem 0;">
                    {pred_count:,.0f} <span style="font-size:1.05rem;font-weight:600;color:#4b5563;">rentals / hour</span>
                  </div>
                  <div style="font-size:0.9rem;font-weight:600;color:#1d4ed8;margin-bottom:0.45rem;">
                    80% Empirical Prediction Interval: {sel_low:,.0f} – {sel_high:,.0f} bikes/hr
                  </div>
                  <div class="z-stripe-track" style="background:rgba(255,255,255,0.65);margin-bottom:0.55rem;"><div class="z-stripe-fill z-stripe-blue" style="width:{capacity_pct}%;"></div></div>
                  <div style="margin-bottom:0.5rem;">
                    <span class="cs-badge {badge_cls}">{badge_text}</span>
                    <span class="cs-badge" style="margin-left:0.35rem;">{ratio_vs_median:.2f}× median</span>
                  </div>
                  <div style="font-size:0.86rem;color:#1f2937;">
                    <strong>Scenario:</strong> {dt_str} ({selected_date.strftime('%A')}) ·
                    <strong>Day Peak:</strong> {day_peak_hr:02d}:00 (~{day_peak_val:,.0f}/hr) · <strong>Hist. 95th pct:</strong> {hist_p95:.0f}/hr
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
                    fillcolor="rgba(37, 99, 235, 0.16)",
                    line=dict(color="rgba(255,255,255,0)"),
                    hoverinfo="skip",
                    name="80% Empirical Uncertainty Band",
                )
            )
            fig_24.add_trace(
                go.Scatter(
                    x=hrs,
                    y=curve_df["predicted_count"],
                    mode="lines+markers",
                    name="24h Predicted Curve",
                    line=dict(color="#2563eb", width=3),
                    hovertemplate="Hour %{x:02d}:00<br>Predicted: %{y:.1f} bikes/hr<extra></extra>",
                )
            )
            fig_24.add_trace(
                go.Scatter(
                    x=[selected_hour],
                    y=[pred_count],
                    mode="markers",
                    name=f"Selected ({selected_hour:02d}:00)",
                    marker=dict(color="#16a34a", size=13, line=dict(color="#ffffff", width=2)),
                )
            )
            fig_24.update_layout(
                title=f"24-Hour What-If Curve for {selected_date} (Fixed Weather Inputs)",
                xaxis_title="Hour of Day (00:00 – 23:00)",
                yaxis_title="Predicted Rentals (bikes / hour)",
                legend=dict(orientation="h", y=1.12, x=0.5, xanchor="center"),
            )
            fig_24.update_xaxes(dtick=2)
            apply_zentra_plotly_theme(fig_24, height=340)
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
            <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:0.75rem;margin-bottom:0.65rem;">
              <div>
                <h3 class="z-card-title" style="margin-bottom:0.15rem;">Model Evaluation &amp; Diagnostic Evidence — {winner_name}</h3>
                <p class="z-card-sub" style="margin-bottom:0;">
                  #1 across all metrics on Days 15–19 validation (RMSLE <strong>{metadata['primary_split']['winner_val_rmsle']:.4f}</strong> [95% CI {cis['rmsle'][0]:.4f}–{cis['rmsle'][1]:.4f}],
                  MAE <strong>{metadata['primary_split']['winner_val_mae']:.2f}</strong>, RMSE <strong>{metadata['primary_split']['winner_val_rmse']:.2f}</strong>) and chronological holdout (RMSLE <strong>{metadata['chronological_split']['winner_val_rmsle']:.4f}</strong>).
                </p>
              </div>
              <span class="cs-badge cs-badge-emerald">✓ Selected Production Pipeline</span>
            </div>
            """
        )

        split_choice = st.radio(
            "Select Validation Partition:",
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
        "★ Selected Model",
        np.where(split_df["family"] == "Baseline", "Baseline", "Candidate"),
    )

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
                color_discrete_map={
                    "★ Selected Model": "#16a34a",
                    "Candidate": "#2563eb",
                    "Baseline": "#94a3b8",
                },
                labels={"val_rmsle": "Validation RMSLE (Lower is Better)", "model": ""},
                title="Validation RMSLE Across Baselines & 5 Candidate Models",
            )
            fig_rmsle.update_traces(textposition="outside")
            fig_rmsle.update_yaxes(autorange="reversed")
            fig_rmsle.update_xaxes(range=[0, split_df["val_rmsle"].max() * 1.18])
            apply_zentra_plotly_theme(fig_rmsle, height=430)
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
                color_discrete_map={
                    "★ Selected Model": "#16a34a",
                    "Candidate": "#db2777",
                    "Baseline": "#94a3b8",
                },
                labels={"val_mae": "Validation MAE (bikes / hour, Lower is Better)", "model": ""},
                title="Validation MAE Across Baselines & 5 Candidate Models",
            )
            fig_mae.update_traces(textposition="outside")
            fig_mae.update_yaxes(autorange="reversed")
            fig_mae.update_xaxes(range=[0, split_df["val_mae"].max() * 1.18])
            apply_zentra_plotly_theme(fig_mae, height=430)
            st.plotly_chart(fig_mae, use_container_width=True)

    with st.container(border=True):
        render_html(
            """
            <h3 class="z-card-title">Full Validation Scoreboard &amp; Overfitting Analysis</h3>
            <p class="z-card-sub">Compare Train RMSLE, Validation RMSLE, Generalization Gap (Val − Train), MAE, RMSE, and Raw Negative Prediction Counts.</p>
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
                    "status": "Status",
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
                color_discrete_sequence=["#2563eb"],
                labels={
                    "count": "Actual Hourly Rentals (bikes / hr)",
                    "predicted": "Predicted Hourly Rentals (bikes / hr)",
                },
                title="Predicted vs. Actual Scatter (Days 15–19, n = 2,860 hrs)",
            )
            fig_pva.add_trace(
                go.Scatter(
                    x=[0, max_axis],
                    y=[0, max_axis],
                    mode="lines",
                    name="Perfect Fit (y = x)",
                    line=dict(color="#111827", dash="dash", width=2),
                )
            )
            apply_zentra_plotly_theme(fig_pva, height=360)
            st.plotly_chart(fig_pva, use_container_width=True)

    with d2:
        with st.container(border=True):
            fig_res = px.histogram(
                val_preds_df,
                x="residual",
                nbins=50,
                color_discrete_sequence=["#db2777"],
                labels={"residual": "Residual Error: Actual − Predicted (bikes / hr)"},
                title="Validation Residual Distribution (Centered Near Zero)",
            )
            fig_res.add_vline(x=0, line_dash="dash", line_color="#111827")
            apply_zentra_plotly_theme(fig_res, height=360)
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
                color_discrete_map={"demand_regime": "#2563eb", "weather": "#d97706"},
                labels={
                    "rmsle": "Validation RMSLE (Lower is Better)",
                    "segment": "",
                    "segment_group": "Segment Type",
                },
                title="Error Breakdown by Time Regime & Weather Category",
            )
            fig_seg.update_traces(textposition="outside")
            fig_seg.update_yaxes(autorange="reversed")
            fig_seg.update_xaxes(range=[0, seg_view["rmsle"].max() * 1.28])
            apply_zentra_plotly_theme(fig_seg, height=360)
            st.plotly_chart(fig_seg, use_container_width=True)

    with d4:
        with st.container(border=True):
            fig_imp = px.bar(
                importance_df,
                x="importance_mean",
                y="feature",
                error_x="importance_std",
                orientation="h",
                color_discrete_sequence=["#16a34a"],
                labels={
                    "importance_mean": "Mean RMSLE Increase When Permuted",
                    "feature": "Raw Input Feature",
                },
                title="Permutation Feature Importance on Held-Out Validation",
            )
            fig_imp.update_yaxes(autorange="reversed")
            apply_zentra_plotly_theme(fig_imp, height=360)
            st.plotly_chart(fig_imp, use_container_width=True)

    with st.expander("View Correlated Input Ablation (`temp` + `atemp` vs. Dropping `atemp`)"):
        st.caption(
            "Because `temp` and `atemp` have Pearson correlation 0.985, we benchmarked Log-Target models with and without `atemp`."
        )
        st.dataframe(ablation_df, use_container_width=True, hide_index=True)


def main() -> None:
    inject_zentra_glass_css()
    data = load_dashboard_data()
    pipeline = load_saved_pipeline()

    render_sidebar(data["metadata"], data["audit"])
    render_zentra_header(data)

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
