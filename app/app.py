"""CycleSense White-Themed Glassmorphism Bento Dashboard (Phase 7)."""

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
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure custom transformer & target inverse function resolve when loading joblib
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
    page_title="CycleSense — Smarter Mobility Insights",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def render_html(html: str) -> None:
    """Strip indentation and blank lines so Markdown never treats HTML as code blocks."""
    cleaned = "\n".join(line.lstrip() for line in html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def inject_bento_glass_css() -> None:
    """Inject modern white bento + periwinkle glassmorphism styling."""
    render_html(
        """
        <style>
        :root {
          color-scheme: light;
          --in-oklab: ;
          --cs-bg: #f4f7fc;
          --cs-card: #ffffff;
          --cs-card-border: rgba(219, 228, 243, 0.95);
          --cs-text: #0f172a;
          --cs-text-muted: #475569;
          --cs-text-soft: #64748b;
          --cs-cobalt: #4b6fe0;
          --cs-cobalt-deep: #3b5bdb;
          --cs-sky: #6b87ea;
          --cs-emerald: #16a34a;
          --cs-amber: #d97706;
          --cs-rose: #dc2626;
          --cs-shadow: 0 10px 28px rgba(30, 58, 138, 0.055), 0 1px 3px rgba(15, 23, 42, 0.04);
          --cs-shadow-hover: 0 16px 34px rgba(59, 91, 219, 0.11), 0 4px 10px rgba(15, 23, 42, 0.05);
        }

        @supports (background: linear-gradient(in oklab, white, black)) {
          :root {
            --in-oklab: in oklab;
          }
        }

        .stApp {
          background-color: var(--cs-bg);
          background-image:
            radial-gradient(circle at 12% 8%, rgba(99, 132, 240, 0.09), transparent 34%),
            radial-gradient(circle at 90% 18%, rgba(165, 180, 252, 0.10), transparent 32%),
            linear-gradient(180deg var(--in-oklab), #f6f8fd 0%, #f1f5fb 100%);
          color: var(--cs-text);
        }

        /* Tighten top padding while preserving Streamlit header button cleanly */
        .block-container {
          padding-top: 1.65rem !important;
          padding-bottom: 2.2rem !important;
          max-width: 1380px;
        }

        /* Hero Gradient Banner + 3D Glass Capsule Backdrop */
        .cs-hero-shell {
          position: relative;
          border-radius: 28px;
          padding: 1.4rem 1.85rem 5.4rem 1.85rem;
          color: #ffffff;
          overflow: clip;
          background:
            radial-gradient(circle at 63% 34%, rgba(255, 255, 255, 0.36), transparent 34%),
            radial-gradient(circle at 86% 20%, rgba(199, 210, 254, 0.42), transparent 40%),
            linear-gradient(125deg var(--in-oklab), #3f60d6 0%, #5c7be8 44%, #7e98f4 74%, #4b6bde 100%);
          box-shadow: 0 20px 46px rgba(59, 91, 219, 0.22);
          border: 1px solid rgba(255, 255, 255, 0.38);
        }

        .cs-hero-art {
          position: absolute;
          inset-inline-end: 8%;
          inset-block-end: 18px;
          width: 470px;
          height: 265px;
          pointer-events: none;
          opacity: 0.98;
        }

        .cs-hero-art svg {
          display: block;
          width: 100%;
          height: 100%;
        }

        .cs-hero-topbar {
          position: relative;
          z-index: 2;
          display: flex;
          flex-wrap: wrap;
          justify-content: space-between;
          align-items: center;
          gap: 0.75rem;
          margin-bottom: 1.55rem;
        }

        .cs-pill-search {
          display: inline-flex;
          align-items: center;
          gap: 0.55rem;
          background: rgba(255, 255, 255, 0.22);
          backdrop-filter: blur(16px) saturate(160%);
          -webkit-backdrop-filter: blur(16px) saturate(160%);
          border: 1px solid rgba(255, 255, 255, 0.36);
          border-radius: 999px;
          padding: 0.48rem 1.05rem;
          font-size: 0.85rem;
          font-weight: 500;
          color: #ffffff;
        }

        .cs-hero-right {
          display: inline-flex;
          align-items: center;
          gap: 0.6rem;
        }

        .cs-icon-circle {
          display: inline-flex;
          align-items: center;
          justify-content: center;
          width: 38px;
          height: 38px;
          border-radius: 999px;
          background: rgba(255, 255, 255, 0.22);
          backdrop-filter: blur(16px);
          border: 1px solid rgba(255, 255, 255, 0.36);
          color: #ffffff;
          font-size: 0.95rem;
        }

        .cs-profile-pill {
          display: inline-flex;
          align-items: center;
          gap: 0.6rem;
          background: rgba(255, 255, 255, 0.22);
          backdrop-filter: blur(16px) saturate(160%);
          -webkit-backdrop-filter: blur(16px) saturate(160%);
          border: 1px solid rgba(255, 255, 255, 0.36);
          border-radius: 999px;
          padding: 0.34rem 0.9rem 0.34rem 0.45rem;
          color: #ffffff;
          font-size: 0.82rem;
          line-height: 1.2;
        }

        .cs-avatar-badge {
          display: inline-flex;
          align-items: center;
          justify-content: center;
          width: 30px;
          height: 30px;
          border-radius: 999px;
          background: rgba(15, 23, 42, 0.72);
          color: #ffffff;
          font-size: 0.88rem;
          font-weight: 700;
        }

        .cs-hero-copy {
          position: relative;
          z-index: 2;
          max-width: 540px;
        }

        .cs-hero-kicker {
          font-size: 0.92rem;
          font-weight: 500;
          color: rgba(255, 255, 255, 0.92);
          margin-bottom: 0.45rem;
        }

        .cs-hero-headline {
          font-size: clamp(1.95rem, 3.2vw, 2.75rem);
          font-weight: 700;
          line-height: 1.12;
          letter-spacing: -0.02em;
          margin: 0 0 0.6rem 0;
          color: #ffffff;
        }

        .cs-hero-sub {
          font-size: 0.93rem;
          line-height: 1.5;
          color: rgba(255, 255, 255, 0.88);
          margin: 0;
        }

        /* 5 Overlapping Glass Pills across the Hero Edge */
        .cs-hero-strip {
          position: relative;
          z-index: 4;
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
          gap: 0.9rem;
          margin: -4.15rem 1.35rem 1.35rem 1.35rem;
          align-items: stretch;
        }

        .cs-strip-glass {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 0.65rem;
          padding: 0.92rem 1.05rem;
          border-radius: 18px;
          background: linear-gradient(135deg var(--in-oklab), rgba(66, 98, 224, 0.72), rgba(103, 130, 238, 0.64));
          backdrop-filter: blur(20px) saturate(180%);
          -webkit-backdrop-filter: blur(20px) saturate(180%);
          border: 1px solid rgba(255, 255, 255, 0.48);
          box-shadow: 0 12px 28px rgba(30, 58, 138, 0.16), inset 0 1px 0 rgba(255, 255, 255, 0.55);
          color: #ffffff;
          min-width: 0;
        }

        .cs-strip-glass-active {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 0.65rem;
          padding: 1.02rem 1.15rem;
          border-radius: 22px;
          background: #ffffff;
          border: 1px solid rgba(219, 228, 243, 0.98);
          box-shadow: 0 16px 36px rgba(30, 58, 138, 0.14);
          color: var(--cs-text);
          transform: translateY(-4px);
          min-width: 0;
        }

        .cs-strip-left {
          display: flex;
          align-items: center;
          gap: 0.72rem;
          min-width: 0;
        }

        .cs-strip-icon {
          display: inline-flex;
          align-items: center;
          justify-content: center;
          width: 38px;
          height: 38px;
          border-radius: 11px;
          flex-shrink: 0;
          font-size: 1rem;
          background: rgba(255, 255, 255, 0.24);
          border: 1px solid rgba(255, 255, 255, 0.42);
        }

        .cs-strip-glass-active .cs-strip-icon {
          background: #eef3ff;
          border: 1px solid #dbe4ff;
          color: var(--cs-cobalt);
        }

        .cs-strip-label {
          font-size: 0.76rem;
          font-weight: 600;
          color: rgba(255, 255, 255, 0.92);
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }

        .cs-strip-glass-active .cs-strip-label {
          color: var(--cs-text-muted);
        }

        .cs-strip-val-row {
          display: flex;
          align-items: baseline;
          gap: 0.42rem;
          flex-wrap: wrap;
        }

        .cs-strip-val {
          font-size: 1.32rem;
          font-weight: 700;
          line-height: 1.15;
          text-shadow: 0 1px 2px rgba(15, 23, 42, 0.14);
        }

        .cs-strip-glass-active .cs-strip-val {
          text-shadow: none;
        }

        .cs-delta-pos {
          font-size: 0.72rem;
          font-weight: 700;
          padding: 0.1rem 0.42rem;
          border-radius: 999px;
          background: rgba(255, 255, 255, 0.22);
          color: #ecfdf5;
        }

        .cs-strip-glass-active .cs-delta-pos {
          background: #ecfdf5;
          color: #15803d;
        }

        .cs-strip-chevron {
          display: inline-flex;
          align-items: center;
          justify-content: center;
          width: 26px;
          height: 26px;
          border-radius: 999px;
          flex-shrink: 0;
          font-size: 0.85rem;
          background: rgba(255, 255, 255, 0.24);
          color: #ffffff;
        }

        .cs-strip-glass-active .cs-strip-chevron {
          background: #f1f5f9;
          color: var(--cs-text-muted);
        }

        /* Navigation Pill Tabs */
        div[data-testid="stTabs"] [data-baseweb="tab-list"] {
          gap: 0.35rem;
          background: rgba(255, 255, 255, 0.94);
          backdrop-filter: blur(14px);
          padding: 0.36rem;
          border-radius: 999px;
          border: 1px solid var(--cs-card-border);
          box-shadow: var(--cs-shadow);
          width: fit-content;
          margin-bottom: 1.05rem;
        }

        div[data-testid="stTabs"] button[role="tab"],
        div[data-testid="stTabs"] [data-baseweb="tab"] {
          border-radius: 999px !important;
          padding: 0.46rem 1.12rem !important;
          min-height: 36px !important;
          font-size: 0.85rem !important;
          font-weight: 600 !important;
          color: var(--cs-text-muted) !important;
          background: transparent !important;
          border: none !important;
          transition: background-color 0.16s ease, color 0.16s ease;
        }

        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"],
        div[data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] {
          background: linear-gradient(135deg, #0f172a, #1e293b) !important;
          color: #ffffff !important;
          border-radius: 999px !important;
          box-shadow: 0 4px 14px rgba(15, 23, 42, 0.18) !important;
        }

        div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
        div[data-testid="stTabs"] [data-baseweb="tab-border"] {
          display: none !important;
        }

        /* Sleek dark pill styling for st.pills quick presets */
        div[data-testid="stPills"] button {
          border-radius: 999px !important;
          font-size: 0.78rem !important;
          font-weight: 600 !important;
          padding: 0.3rem 0.78rem !important;
          border: 1px solid #e2e8f0 !important;
          background: #f8fafc !important;
          color: #334155 !important;
        }

        div[data-testid="stPills"] button[aria-pressed="true"],
        div[data-testid="stPills"] button[data-selected="true"] {
          background: #0f172a !important;
          border-color: #0f172a !important;
          color: #ffffff !important;
          box-shadow: 0 4px 10px rgba(15, 23, 42, 0.16) !important;
        }

        /* Pure White Elevated Bento Cards via st.container(border=True) */
        div[data-testid="stVerticalBlockBorderWrapper"] {
          background: var(--cs-card);
          border: 1px solid var(--cs-card-border) !important;
          border-radius: 22px !important;
          box-shadow: var(--cs-shadow);
          padding: 0.95rem 1.15rem !important;
        }

        @media (prefers-reduced-motion: no-preference) {
          div[data-testid="stVerticalBlockBorderWrapper"],
          .cs-bento-card {
            transition: transform 0.2s ease, box-shadow 0.2s ease;
          }
          .cs-bento-card:hover {
            transform: translateY(-2px);
            box-shadow: var(--cs-shadow-hover);
          }
        }

        /* Pure HTML Bento Sparkline Cards Grid */
        .cs-bento-grid-3 {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
          gap: 0.95rem;
          margin-bottom: 0.95rem;
        }

        .cs-bento-card {
          background: var(--cs-card);
          border: 1px solid var(--cs-card-border);
          border-radius: 22px;
          padding: 1.05rem 1.15rem;
          box-shadow: var(--cs-shadow);
          min-width: 0;
        }

        .cs-card-head {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 0.5rem;
          margin-bottom: 0.55rem;
        }

        .cs-card-title-wrap {
          display: flex;
          align-items: center;
          gap: 0.55rem;
          min-width: 0;
        }

        .cs-soft-icon {
          display: inline-flex;
          align-items: center;
          justify-content: center;
          width: 32px;
          height: 32px;
          border-radius: 10px;
          font-size: 0.92rem;
          flex-shrink: 0;
        }

        .cs-soft-blue { background: #eff6ff; color: #2563eb; border: 1px solid #dbeafe; }
        .cs-soft-green { background: #f0fdf4; color: #16a34a; border: 1px solid #dcfce7; }
        .cs-soft-amber { background: #fffbeb; color: #d97706; border: 1px solid #fef3c7; }
        .cs-soft-violet { background: #f5f3ff; color: #7c3aed; border: 1px solid #ede9fe; }

        .cs-card-title {
          font-size: 0.93rem;
          font-weight: 600;
          color: var(--cs-text);
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }

        .cs-arrow-btn {
          display: inline-flex;
          align-items: center;
          justify-content: center;
          width: 28px;
          height: 28px;
          border-radius: 999px;
          background: #f8fafc;
          border: 1px solid #e2e8f0;
          color: var(--cs-text-muted);
          font-size: 0.82rem;
          flex-shrink: 0;
        }

        .cs-card-sub {
          font-size: 0.78rem;
          color: var(--cs-text-soft);
          margin-bottom: 0.35rem;
        }

        .cs-metric-row {
          display: flex;
          align-items: center;
          gap: 0.55rem;
          margin-bottom: 0.75rem;
        }

        .cs-big-num {
          font-size: 1.95rem;
          font-weight: 700;
          letter-spacing: -0.02em;
          color: var(--cs-text);
          line-height: 1.1;
        }

        .cs-trend-circle-up {
          display: inline-flex;
          align-items: center;
          justify-content: center;
          width: 24px;
          height: 24px;
          border-radius: 999px;
          background: #22c55e;
          color: #ffffff;
          font-size: 0.76rem;
          font-weight: 800;
        }

        .cs-trend-circle-down {
          display: inline-flex;
          align-items: center;
          justify-content: center;
          width: 24px;
          height: 24px;
          border-radius: 999px;
          background: #dc2626;
          color: #ffffff;
          font-size: 0.76rem;
          font-weight: 800;
        }

        .cs-spark-bars {
          display: flex;
          align-items: flex-end;
          gap: 4px;
          height: 46px;
          padding: 0.15rem 0;
        }

        .cs-spark-bar {
          flex: 1;
          border-radius: 999px;
          min-width: 3px;
        }

        .cs-spark-foot {
          display: flex;
          justify-content: space-between;
          font-size: 0.72rem;
          color: var(--cs-text-soft);
          margin-top: 0.25rem;
        }

        /* 2x2 Micro-stat Ring Grid inside Medium Bento Cards */
        .cs-split-stat-head {
          display: flex;
          justify-content: space-between;
          align-items: flex-start;
          gap: 0.75rem;
          margin-bottom: 0.35rem;
        }

        .cs-micro-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 0.45rem 0.9rem;
        }

        .cs-micro-item {
          display: flex;
          flex-direction: column;
        }

        .cs-micro-top {
          display: flex;
          align-items: center;
          gap: 0.35rem;
          font-size: 0.92rem;
          font-weight: 700;
          color: var(--cs-text);
        }

        .cs-micro-lbl {
          font-size: 0.72rem;
          color: var(--cs-text-soft);
        }

        .cs-ring {
          display: inline-block;
          width: 9px;
          height: 9px;
          border-radius: 999px;
          border: 2.5px solid #16a34a;
          background: #ffffff;
        }

        .cs-ring-amber { border-color: #d97706; }
        .cs-ring-blue { border-color: #2563eb; }
        .cs-ring-rose { border-color: #dc2626; }

        /* Chat Assistant Bubbles (Right Panel) */
        .cs-chat-bot {
          display: flex;
          align-items: flex-start;
          gap: 0.55rem;
          margin-bottom: 0.65rem;
        }

        .cs-bot-avatar {
          display: inline-flex;
          align-items: center;
          justify-content: center;
          width: 28px;
          height: 28px;
          border-radius: 999px;
          background: #eff6ff;
          border: 1px solid #dbeafe;
          color: var(--cs-cobalt);
          font-size: 0.85rem;
          flex-shrink: 0;
          margin-top: 2px;
        }

        .cs-bot-bubble {
          background: #f5f7fc;
          border: 1px solid #e6ecf7;
          border-radius: 14px;
          padding: 0.62rem 0.85rem;
          font-size: 0.84rem;
          color: var(--cs-text);
          line-height: 1.42;
        }

        .cs-user-row {
          display: flex;
          justify-content: flex-end;
          margin-bottom: 0.65rem;
        }

        .cs-user-bubble {
          background: linear-gradient(135deg var(--in-oklab), #4b6fe0, #6480e6);
          color: #ffffff;
          border-radius: 14px 14px 4px 14px;
          padding: 0.62rem 0.9rem;
          font-size: 0.83rem;
          line-height: 1.42;
          max-width: 90%;
          box-shadow: 0 6px 16px rgba(75, 111, 224, 0.22);
        }

        .cs-badge {
          display: inline-flex;
          align-items: center;
          gap: 0.3rem;
          padding: 0.22rem 0.65rem;
          border-radius: 999px;
          font-size: 0.76rem;
          font-weight: 700;
          border: 1px solid #bfdbfe;
          background: #eff6ff;
          color: #1e40af;
        }

        .cs-badge-emerald { border-color: #bbf7d0; background: #f0fdf4; color: #166534; }
        .cs-badge-violet { border-color: #ddd6fe; background: #f5f3ff; color: #5b21b6; }
        .cs-badge-amber { border-color: #fde68a; background: #fffbeb; color: #92400e; }

        .cs-banner {
          background: #ffffff;
          border-left: 4px solid var(--cs-cobalt);
          border-top: 1px solid var(--cs-card-border);
          border-right: 1px solid var(--cs-card-border);
          border-bottom: 1px solid var(--cs-card-border);
          border-radius: 14px;
          padding: 0.8rem 1rem;
          margin-bottom: 0.9rem;
          font-size: 0.88rem;
          color: var(--cs-text-muted);
          box-shadow: var(--cs-shadow);
        }

        /* Forced Colors / Windows High Contrast fallback */
        @media (forced-colors: active) {
          .cs-hero-shell,
          .cs-strip-glass,
          .cs-strip-glass-active,
          .cs-bento-card,
          .cs-banner,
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
    """Load dataset and verified Phase 1-6 reports."""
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

    metadata = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    audit = json.loads((REPORTS_DIR / "data_audit.json").read_text(encoding="utf-8"))
    comparison_df = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
    ablation_df = pd.read_csv(REPORTS_DIR / "atemp_ablation.csv")
    val_preds_df = pd.read_csv(REPORTS_DIR / "validation_predictions.csv")
    val_preds_df["datetime"] = pd.to_datetime(val_preds_df["datetime"], errors="raise")
    segment_df = pd.read_csv(REPORTS_DIR / "winner_segment_errors.csv")
    importance_df = pd.read_csv(REPORTS_DIR / "winner_feature_importance.csv")
    submission_df = pd.read_csv(REPORTS_DIR / "submission.csv")

    return {
        "train_df": train_df,
        "metadata": metadata,
        "audit": audit,
        "comparison_df": comparison_df,
        "ablation_df": ablation_df,
        "val_preds_df": val_preds_df,
        "segment_df": segment_df,
        "importance_df": importance_df,
        "submission_df": submission_df,
    }


def apply_bento_plotly_theme(fig: go.Figure, height: int = 310) -> go.Figure:
    """Apply clean, crisp white-card Plotly styling."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#0f172a", size=11.5),
        title_font=dict(color="#0f172a", size=14),
        margin=dict(l=28, r=16, t=34, b=28),
        legend=dict(
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="rgba(219,228,243,0.9)",
            borderwidth=1,
        ),
        hoverlabel=dict(bgcolor="#ffffff", font_color="#0f172a"),
    )
    fig.update_xaxes(gridcolor="rgba(226, 232, 240, 0.55)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(226, 232, 240, 0.55)", zeroline=False)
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


def build_sparkline_bars(
    values: list[float],
    color_strong: str,
    color_soft: str,
    highlight_mode: str = "top",
) -> str:
    """Generate clean vertical rounded CSS sparkline bars normalized to container height."""
    max_v = max(values) if values and max(values) > 0 else 1.0
    threshold = max_v * 0.68
    bars_html = []
    last_idx = len(values) - 1
    for idx, v in enumerate(values):
        pct = max(16, int(round((v / max_v) * 100)))
        if highlight_mode == "last":
            fill = color_strong if idx == last_idx else color_soft
        else:
            fill = color_strong if v >= threshold else color_soft
        bars_html.append(
            f'<div class="cs-spark-bar" style="height:{pct}%;background:{fill};"></div>'
        )
    return "".join(bars_html)


def render_hero_and_strip(data: dict[str, Any]) -> None:
    """Render the signature periwinkle-glass hero with 3D capsule SVG and 5 overlapping glass cards."""
    train_df: pd.DataFrame = data["train_df"]
    metadata: dict[str, Any] = data["metadata"]
    audit: dict[str, Any] = data["audit"]

    mean_2011 = float(train_df.loc[train_df["year"] == 2011, "count"].mean())
    mean_2012 = float(train_df.loc[train_df["year"] == 2012, "count"].mean())
    yoy_pct = ((mean_2012 - mean_2011) / mean_2011) * 100.0 if mean_2011 > 0 else 0.0
    val_rmsle = float(metadata["primary_split"]["winner_val_rmsle"])
    val_mae = float(metadata["primary_split"]["winner_val_mae"])
    test_rows = int(metadata["test_prediction_rows"])

    hero_svg = """
    <svg viewBox="0 0 470 265" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <defs>
        <radialGradient id="haloGlow" cx="50%" cy="62%" r="48%">
          <stop offset="0%" stop-color="#ffffff" stop-opacity="0.55"/>
          <stop offset="55%" stop-color="#bfdbfe" stop-opacity="0.18"/>
          <stop offset="100%" stop-color="#3b5bdb" stop-opacity="0"/>
        </radialGradient>
        <linearGradient id="capBody" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stop-color="#ffffff" stop-opacity="0.82"/>
          <stop offset="32%" stop-color="#93c5fd" stop-opacity="0.42"/>
          <stop offset="72%" stop-color="#2563eb" stop-opacity="0.62"/>
          <stop offset="100%" stop-color="#1e40af" stop-opacity="0.72"/>
        </linearGradient>
        <linearGradient id="capSpec" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%" stop-color="#ffffff" stop-opacity="0.92"/>
          <stop offset="50%" stop-color="#ffffff" stop-opacity="0.12"/>
          <stop offset="100%" stop-color="#dbeafe" stop-opacity="0.78"/>
        </linearGradient>
        <linearGradient id="rimStroke" x1="0%" y1="0%" x2="0%" y2="100%">
          <stop offset="0%" stop-color="#ffffff" stop-opacity="0.98"/>
          <stop offset="100%" stop-color="#60a5fa" stop-opacity="0.45"/>
        </linearGradient>
      </defs>
      <circle cx="235" cy="182" r="145" fill="url(#haloGlow)"/>
      <g transform="translate(235, 225)">
        <g transform="rotate(-54)">
          <rect x="-25" y="-138" width="50" height="122" rx="25" fill="url(#capBody)" stroke="url(#rimStroke)" stroke-width="2.2"/>
          <rect x="-15" y="-128" width="12" height="98" rx="6" fill="url(#capSpec)" opacity="0.65"/>
        </g>
        <g transform="rotate(-27)">
          <rect x="-25" y="-160" width="50" height="142" rx="25" fill="url(#capBody)" stroke="url(#rimStroke)" stroke-width="2.2"/>
          <rect x="-15" y="-149" width="12" height="114" rx="6" fill="url(#capSpec)" opacity="0.7"/>
        </g>
        <g transform="rotate(0)">
          <rect x="-26" y="-172" width="52" height="152" rx="26" fill="url(#capBody)" stroke="url(#rimStroke)" stroke-width="2.5"/>
          <rect x="-15" y="-160" width="13" height="122" rx="6.5" fill="url(#capSpec)" opacity="0.78"/>
        </g>
        <g transform="rotate(27)">
          <rect x="-25" y="-160" width="50" height="142" rx="25" fill="url(#capBody)" stroke="url(#rimStroke)" stroke-width="2.2"/>
          <rect x="-15" y="-149" width="12" height="114" rx="6" fill="url(#capSpec)" opacity="0.7"/>
        </g>
        <g transform="rotate(54)">
          <rect x="-25" y="-138" width="50" height="122" rx="25" fill="url(#capBody)" stroke="url(#rimStroke)" stroke-width="2.2"/>
          <rect x="-15" y="-128" width="12" height="98" rx="6" fill="url(#capSpec)" opacity="0.65"/>
        </g>
      </g>
    </svg>
    """

    render_html(
        f"""
        <div class="cs-hero-shell">
          <div class="cs-hero-art">{hero_svg}</div>
          <div class="cs-hero-topbar">
            <div class="cs-pill-search">
              <span>🔍</span>
              <span>CycleSense · Capital Bikeshare D.C. (2011–2012) · Hourly Forecasting</span>
            </div>
            <div class="cs-hero-right">
              <div class="cs-icon-circle" title="What-If Estimator Active">⚡</div>
              <div class="cs-profile-pill">
                <span class="cs-avatar-badge">GB</span>
                <div>
                  <div style="font-weight:700;">Gradient Boosting</div>
                  <div style="font-size:0.72rem;opacity:0.86;">Log Target · Active</div>
                </div>
              </div>
            </div>
          </div>
          <div class="cs-hero-copy">
            <div class="cs-hero-kicker">Welcome to CycleSense 👋</div>
            <h1 class="cs-hero-headline">Your Mobility,<br/>Smarter Insights</h1>
            <p class="cs-hero-sub">
              Explore city-wide hourly bicycle demand, inspect validation across five models, and run real-time what-if forecasts.
            </p>
          </div>
        </div>

        <div class="cs-hero-strip">
          <div class="cs-strip-glass">
            <div class="cs-strip-left">
              <div class="cs-strip-icon">🕒</div>
              <div>
                <div class="cs-strip-label">Labelled Hours</div>
                <div class="cs-strip-val-row">
                  <span class="cs-strip-val">{audit['shapes']['train'][0]:,}</span>
                  <span class="cs-delta-pos">0 nulls</span>
                </div>
              </div>
            </div>
            <span class="cs-strip-chevron">›</span>
          </div>

          <div class="cs-strip-glass">
            <div class="cs-strip-left">
              <div class="cs-strip-icon">📈</div>
              <div>
                <div class="cs-strip-label">2012 Growth</div>
                <div class="cs-strip-val-row">
                  <span class="cs-strip-val">+{yoy_pct:.1f}%</span>
                  <span class="cs-delta-pos">↑ YoY</span>
                </div>
              </div>
            </div>
            <span class="cs-strip-chevron">›</span>
          </div>

          <div class="cs-strip-glass-active">
            <div class="cs-strip-left">
              <div class="cs-strip-icon">🎯</div>
              <div>
                <div class="cs-strip-label">Validation RMSLE</div>
                <div class="cs-strip-val-row">
                  <span class="cs-strip-val">{val_rmsle:.4f}</span>
                  <span class="cs-delta-pos">↓ #1 Best</span>
                </div>
              </div>
            </div>
            <span class="cs-strip-chevron">›</span>
          </div>

          <div class="cs-strip-glass">
            <div class="cs-strip-left">
              <div class="cs-strip-icon">🚲</div>
              <div>
                <div class="cs-strip-label">Validation MAE</div>
                <div class="cs-strip-val-row">
                  <span class="cs-strip-val">{val_mae:.1f}</span>
                  <span class="cs-delta-pos">bikes/hr</span>
                </div>
              </div>
            </div>
            <span class="cs-strip-chevron">›</span>
          </div>

          <div class="cs-strip-glass">
            <div class="cs-strip-left">
              <div class="cs-strip-icon">🧪</div>
              <div>
                <div class="cs-strip-label">Test Forecasts</div>
                <div class="cs-strip-val-row">
                  <span class="cs-strip-val">{test_rows:,}</span>
                  <span class="cs-delta-pos">ready</span>
                </div>
              </div>
            </div>
            <span class="cs-strip-chevron">›</span>
          </div>
        </div>
        """
    )


def render_sidebar(metadata: dict[str, Any], audit: dict[str, Any]) -> None:
    """Compact optional sidebar with scope discipline and pipeline audit summary."""
    with st.sidebar:
        st.markdown("#### CycleSense Pipeline Info")
        st.info(
            f"**Selected Model:** {metadata['winner_model']}\n\n"
            f"**Primary Val RMSLE:** {metadata['primary_split']['winner_val_rmsle']:.4f}\n\n"
            f"**Chronological RMSLE:** {metadata['chronological_split']['winner_val_rmsle']:.4f}"
        )
        st.markdown("**Scope Guardrails**")
        st.caption(
            "• City-wide hourly rental count (`count`) only—no station IDs.\n"
            "• `casual` & `registered` excluded to prevent target leakage.\n"
            "• What-if inputs are user-entered (no live weather API).\n"
            f"• Weather code 4 has only {audit['weather_counts']['train'].get('4', 1)} training row."
        )


def render_command_center(data: dict[str, Any], pipeline) -> None:
    """Section 1: Signature Bento Grid + Interactive What-If Assistant Panel."""
    train_df: pd.DataFrame = data["train_df"]
    comp_df: pd.DataFrame = data["comparison_df"]
    metadata: dict[str, Any] = data["metadata"]

    work_hourly = (
        train_df[train_df["workingday"] == 1].groupby("hour")["count"].mean().tolist()
    )
    nonwork_hourly = (
        train_df[train_df["workingday"] == 0].groupby("hour")["count"].mean().tolist()
    )
    peak_work_val = max(work_hourly)
    mean_all = float(train_df["count"].mean())
    peak_vs_avg = ((peak_work_val - mean_all) / mean_all) * 100.0

    # Primary split RMSLE across models for sparkline 2
    prim_df = comp_df[comp_df["split"] == "competition_days_1_14_vs_15_19"].copy()
    time_base_rmsle = float(
        prim_df.loc[
            prim_df["model"] == "Baseline (Hour x WorkingDay Mean)", "val_rmsle"
        ].iloc[0]
    )
    win_rmsle = float(metadata["primary_split"]["winner_val_rmsle"])
    rmsle_cut_pct = ((time_base_rmsle - win_rmsle) / time_base_rmsle) * 100.0
    spark_models = prim_df.sort_values("val_rmsle", ascending=False)["val_rmsle"].tolist()

    # Weather drop card stats
    w_means = train_df.groupby("weather")["count"].mean().to_dict()
    w1_mean = float(w_means.get(1, 205.2))
    w3_mean = float(w_means.get(3, 118.9))
    weather_drop_pct = ((w1_mean - w3_mean) / w1_mean) * 100.0
    temp_bins = pd.qcut(train_df["temp"], q=14, duplicates="drop")
    temp_spark = (
        train_df.groupby(temp_bins, observed=False)["count"].mean().dropna().tolist()
    )

    bars_commute = build_sparkline_bars(work_hourly, "#3b82f6", "#cbd5e1", highlight_mode="top")
    bars_models = build_sparkline_bars(spark_models, "#16a34a", "#bbf7d0", highlight_mode="last")
    bars_weather = build_sparkline_bars(temp_spark, "#f59e0b", "#fde68a", highlight_mode="top")

    left_bento, right_assistant = st.columns([2.05, 1.0], gap="medium")

    with left_bento:
        # Row 1: 3 Sparkline Bento Cards
        render_html(
            f"""
            <div class="cs-bento-grid-3">
              <div class="cs-bento-card">
                <div class="cs-card-head">
                  <div class="cs-card-title-wrap">
                    <span class="cs-soft-icon cs-soft-blue">🚲</span>
                    <span class="cs-card-title">Commute Peak</span>
                  </div>
                  <span class="cs-arrow-btn">↗</span>
                </div>
                <div class="cs-card-sub">Working Days · 5 PM Peak</div>
                <div class="cs-metric-row">
                  <span class="cs-big-num">{peak_work_val:.0f}/hr</span>
                  <span class="cs-trend-circle-up" title="+{peak_vs_avg:.0f}% vs overall mean">↗</span>
                </div>
                <div class="cs-spark-bars">{bars_commute}</div>
                <div class="cs-spark-foot"><span>00:00</span><span>+{peak_vs_avg:.0f}% vs mean</span><span>23:00</span></div>
              </div>

              <div class="cs-bento-card">
                <div class="cs-card-head">
                  <div class="cs-card-title-wrap">
                    <span class="cs-soft-icon cs-soft-green">📊</span>
                    <span class="cs-card-title">Error Reduction</span>
                  </div>
                  <span class="cs-arrow-btn">↗</span>
                </div>
                <div class="cs-card-sub">vs. Time-Aware Baseline</div>
                <div class="cs-metric-row">
                  <span class="cs-big-num">{rmsle_cut_pct:.1f}%</span>
                  <span class="cs-trend-circle-up" title="Lower error than baseline">↗</span>
                </div>
                <div class="cs-spark-bars">{bars_models}</div>
                <div class="cs-spark-foot"><span>Base 0.574</span><span>12 runs</span><span>GB 0.306</span></div>
              </div>

              <div class="cs-bento-card">
                <div class="cs-card-head">
                  <div class="cs-card-title-wrap">
                    <span class="cs-soft-icon cs-soft-amber">🌧</span>
                    <span class="cs-card-title">Weather Sensitivity</span>
                  </div>
                  <span class="cs-arrow-btn">↗</span>
                </div>
                <div class="cs-card-sub">Clear vs. Light Rain/Snow</div>
                <div class="cs-metric-row">
                  <span class="cs-big-num">{weather_drop_pct:.1f}%</span>
                  <span class="cs-trend-circle-down" title="Demand drops in precipitation">↘</span>
                </div>
                <div class="cs-spark-bars">{bars_weather}</div>
                <div class="cs-spark-foot"><span>Cold 1°C</span><span>Temp Curve</span><span>Warm 41°C</span></div>
              </div>
            </div>
            """
        )

        # Row 2: 2 Medium Analytical Bento Cards
        b_col1, b_col2 = st.columns(2, gap="medium")

        with b_col1:
            with st.container(border=True):
                work_8am = float(work_hourly[8])
                work_5pm = float(work_hourly[17])
                wknd_1pm = float(nonwork_hourly[13])
                night_avg = float(
                    train_df[train_df["hour"].isin([0, 1, 2, 3, 4, 5])]["count"].mean()
                )

                render_html(
                    f"""
                    <div class="cs-card-head">
                      <div class="cs-card-title-wrap">
                        <span class="cs-soft-icon cs-soft-blue">⏱</span>
                        <span class="cs-card-title">Hourly Demand Rhythm</span>
                      </div>
                      <span class="cs-arrow-btn">↗</span>
                    </div>
                    <div class="cs-card-sub">Historical City-Wide Averages</div>
                    <div class="cs-split-stat-head">
                      <div class="cs-big-num">{mean_all:.1f}<span style="font-size:0.95rem;font-weight:500;color:#64748b;"> /hr</span></div>
                      <div class="cs-micro-grid">
                        <div class="cs-micro-item">
                          <div class="cs-micro-top">{work_8am:.0f} <span class="cs-ring"></span></div>
                          <div class="cs-micro-lbl">8 AM Work</div>
                        </div>
                        <div class="cs-micro-item">
                          <div class="cs-micro-top">{work_5pm:.0f} <span class="cs-ring cs-ring-blue"></span></div>
                          <div class="cs-micro-lbl">5 PM Work</div>
                        </div>
                        <div class="cs-micro-item">
                          <div class="cs-micro-top">{wknd_1pm:.0f} <span class="cs-ring cs-ring-amber"></span></div>
                          <div class="cs-micro-lbl">1 PM Leisure</div>
                        </div>
                        <div class="cs-micro-item">
                          <div class="cs-micro-top">{night_avg:.0f} <span class="cs-ring cs-ring-rose"></span></div>
                          <div class="cs-micro-lbl">Night 0–5h</div>
                        </div>
                      </div>
                    </div>
                    """
                )

                day_opt = st.radio(
                    "Profile",
                    ["Working Day", "Non-Working Day"],
                    horizontal=True,
                    label_visibility="collapsed",
                    key="cc_bento_day",
                )
                series_vals = work_hourly if day_opt == "Working Day" else nonwork_hourly
                bar_colors = [
                    "#3b82f6" if v >= max(series_vals) * 0.72 else "#cbd5e1"
                    for v in series_vals
                ]
                fig_hr = go.Figure(
                    go.Bar(
                        x=list(range(24)),
                        y=series_vals,
                        marker_color=bar_colors,
                        hovertemplate="Hour %{x}:00<br>Avg: %{y:.1f} rentals<extra></extra>",
                    )
                )
                peak_h = int(np.argmax(series_vals))
                fig_hr.add_trace(
                    go.Scatter(
                        x=[peak_h],
                        y=[series_vals[peak_h] + 22],
                        mode="markers",
                        marker=dict(color="#16a34a", size=9, line=dict(color="#ffffff", width=2)),
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
                fig_hr.update_xaxes(dtick=4, title_text=None)
                fig_hr.update_yaxes(showticklabels=True, title_text=None)
                apply_bento_plotly_theme(fig_hr, height=225)
                fig_hr.update_layout(
                    margin=dict(l=24, r=8, t=8, b=22),
                    showlegend=False,
                    bargap=0.42,
                )
                st.plotly_chart(fig_hr, use_container_width=True)

        with b_col2:
            with st.container(border=True):
                win_mae = float(metadata["primary_split"]["winner_val_mae"])
                win_rmse = float(metadata["primary_split"]["winner_val_rmse"])
                chrono_rmsle = float(metadata["chronological_split"]["winner_val_rmsle"])

                render_html(
                    f"""
                    <div class="cs-card-head">
                      <div class="cs-card-title-wrap">
                        <span class="cs-soft-icon cs-soft-violet">⚡</span>
                        <span class="cs-card-title">Model Benchmark</span>
                      </div>
                      <span class="cs-arrow-btn">↗</span>
                    </div>
                    <div class="cs-card-sub">Log-Target Candidates & Time Baseline</div>
                    <div class="cs-split-stat-head">
                      <div class="cs-big-num">{win_rmsle:.3f}<span style="font-size:0.85rem;font-weight:500;color:#64748b;"> RMSLE</span></div>
                      <div class="cs-micro-grid">
                        <div class="cs-micro-item">
                          <div class="cs-micro-top">{win_mae:.1f} <span class="cs-ring"></span></div>
                          <div class="cs-micro-lbl">Val MAE</div>
                        </div>
                        <div class="cs-micro-item">
                          <div class="cs-micro-top">{win_rmse:.1f} <span class="cs-ring cs-ring-blue"></span></div>
                          <div class="cs-micro-lbl">Val RMSE</div>
                        </div>
                        <div class="cs-micro-item">
                          <div class="cs-micro-top">{chrono_rmsle:.3f} <span class="cs-ring cs-ring-amber"></span></div>
                          <div class="cs-micro-lbl">Future Split</div>
                        </div>
                        <div class="cs-micro-item">
                          <div class="cs-micro-top">0 <span class="cs-ring"></span></div>
                          <div class="cs-micro-lbl">Neg Preds</div>
                        </div>
                      </div>
                    </div>
                    """
                )

                cmp_split_opt = st.radio(
                    "Split",
                    ["Days 15–19", "Future 2012"],
                    horizontal=True,
                    label_visibility="collapsed",
                    key="cc_bento_cmp_split",
                )
                cmp_key = (
                    "competition_days_1_14_vs_15_19"
                    if cmp_split_opt == "Days 15–19"
                    else "chronological_before_vs_after_2012_07_01"
                )
                split_cmp_df = comp_df[comp_df["split"] == cmp_key].copy()
                compact_models = [
                    "Baseline (Hour x WorkingDay Mean)",
                    "Ridge Regression (Log Target)",
                    "Linear Regression (Log Target)",
                    "Decision Tree (Log Target)",
                    "Random Forest (Log Target)",
                    "Gradient Boosting (Log Target)",
                ]
                short_names = {
                    "Baseline (Hour x WorkingDay Mean)": "Time Base",
                    "Ridge Regression (Log Target)": "Ridge",
                    "Linear Regression (Log Target)": "Linear",
                    "Decision Tree (Log Target)": "Tree",
                    "Random Forest (Log Target)": "RF",
                    "Gradient Boosting (Log Target)": "GB (Win)",
                }
                sub_cmp = split_cmp_df[split_cmp_df["model"].isin(compact_models)].sort_values(
                    "val_rmsle", ascending=False
                )
                labels_x = [short_names[m] for m in sub_cmp["model"]]
                vals_y = sub_cmp["val_rmsle"].tolist()
                cols_cmp = [
                    "#16a34a" if m == "Gradient Boosting (Log Target)" else "#cbd5e1"
                    for m in sub_cmp["model"]
                ]
                fig_cmp = go.Figure(
                    go.Bar(
                        x=labels_x,
                        y=vals_y,
                        marker_color=cols_cmp,
                        text=[f"{v:.2f}" for v in vals_y],
                        textposition="outside",
                        hovertemplate="%{x}<br>Val RMSLE: %{y:.4f}<extra></extra>",
                    )
                )
                win_x = "GB (Win)"
                win_y = float(
                    sub_cmp.loc[
                        sub_cmp["model"] == "Gradient Boosting (Log Target)", "val_rmsle"
                    ].iloc[0]
                )
                fig_cmp.add_trace(
                    go.Scatter(
                        x=[win_x],
                        y=[win_y + max(vals_y) * 0.14],
                        mode="markers",
                        marker=dict(color="#16a34a", size=9, line=dict(color="#ffffff", width=2)),
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
                fig_cmp.update_yaxes(range=[0, max(vals_y) * 1.28], title_text=None)
                fig_cmp.update_xaxes(title_text=None)
                apply_bento_plotly_theme(fig_cmp, height=225)
                fig_cmp.update_layout(
                    margin=dict(l=24, r=8, t=8, b=22),
                    showlegend=False,
                    bargap=0.45,
                )
                st.plotly_chart(fig_cmp, use_container_width=True)

    with right_assistant:
        with st.container(border=True):
            render_html(
                """
                <div class="cs-card-head">
                  <div class="cs-card-title-wrap">
                    <span class="cs-soft-icon cs-soft-blue">✨</span>
                    <span class="cs-card-title">Mobility Assistant</span>
                  </div>
                  <span class="cs-arrow-btn">↗</span>
                </div>
                <div class="cs-card-sub">Live What-If Estimator (Not Live Weather)</div>
                """
            )

            presets = {
                "Rush 8 AM": {
                    "hour": 8,
                    "workingday": 1,
                    "weather": 1,
                    "temp": 24.6,
                    "humidity": 55,
                    "date": date(2012, 6, 15),
                },
                "Weekend": {
                    "hour": 13,
                    "workingday": 0,
                    "weather": 1,
                    "temp": 27.0,
                    "humidity": 48,
                    "date": date(2012, 6, 16),
                },
                "Rainy 5 PM": {
                    "hour": 17,
                    "workingday": 1,
                    "weather": 3,
                    "temp": 16.0,
                    "humidity": 88,
                    "date": date(2012, 10, 15),
                },
                "Night 2 AM": {
                    "hour": 2,
                    "workingday": 1,
                    "weather": 1,
                    "temp": 18.0,
                    "humidity": 72,
                    "date": date(2012, 6, 15),
                },
            }

            if hasattr(st, "pills"):
                preset_choice = st.pills(
                    "Quick Scenario",
                    options=list(presets.keys()),
                    default="Rush 8 AM",
                    label_visibility="collapsed",
                    key="cc_preset",
                )
            else:
                preset_choice = st.radio(
                    "Quick Scenario",
                    options=list(presets.keys()),
                    horizontal=True,
                    label_visibility="collapsed",
                    key="cc_preset",
                )
            preset_key = preset_choice or "Rush 8 AM"
            chosen = presets[preset_key]

            # Compute forecast from live widget state (using session_state defaults on first load)
            h_key = f"cc_h_{preset_key}"
            t_key = f"cc_t_{preset_key}"
            w_key = f"cc_w_{preset_key}"
            wk_key = f"cc_wk_{preset_key}"

            q_hour = int(st.session_state.get(h_key, chosen["hour"]))
            q_temp = float(st.session_state.get(t_key, chosen["temp"]))
            q_weather = int(st.session_state.get(w_key, chosen["weather"]))
            q_work = int(st.session_state.get(wk_key, chosen["workingday"]))

            q_date = chosen["date"]
            q_dt_str = datetime(
                q_date.year, q_date.month, q_date.day, q_hour, 0, 0
            ).strftime("%Y-%m-%d %H:%M:%S")
            q_row = {
                "datetime": q_dt_str,
                "season": infer_season_from_month(q_date.month),
                "holiday": 0,
                "workingday": q_work,
                "weather": q_weather,
                "temp": q_temp,
                "atemp": float(q_temp + 1.5),
                "humidity": float(chosen["humidity"]),
                "windspeed": 12.0,
            }
            st.session_state["studio_preview_dt"] = q_dt_str
            st.session_state["studio_last_input"] = q_row
            q_pred = predict_single_hour(pipeline, q_row)
            q_badge, q_cls = demand_regime_badge(q_pred)

            render_html(
                f"""
                <div style="margin-top:0.35rem;margin-bottom:0.65rem;">
                  <div class="cs-chat-bot">
                    <span class="cs-bot-avatar">🤖</span>
                    <div class="cs-bot-bubble">
                      Ready to forecast hourly demand using our validated <strong>Gradient Boosting</strong> pipeline.
                    </div>
                  </div>
                  <div class="cs-user-row">
                    <div class="cs-user-bubble">
                      Forecast <strong>{q_hour:02d}:00</strong> · <strong>{'Working Day' if q_work == 1 else 'Weekend / Off'}</strong> · <strong>{q_temp:.1f}°C</strong> ({WEATHER_LABELS[q_weather]}).
                    </div>
                  </div>
                  <div class="cs-chat-bot">
                    <span class="cs-bot-avatar">🚲</span>
                    <div class="cs-bot-bubble" style="width:100%;background:linear-gradient(135deg var(--in-oklab), #f8faff, #f1f5ff);border-color:#dbeafe;">
                      <div style="font-size:0.75rem;color:#475569;margin-bottom:0.15rem;">Estimated City-Wide Demand</div>
                      <div style="font-size:1.65rem;font-weight:800;color:#0f172a;line-height:1.12;">{q_pred:,.0f} <span style="font-size:0.88rem;font-weight:600;color:#475569;">rentals / hr</span></div>
                      <div style="margin-top:0.42rem;"><span class="cs-badge {q_cls}">{q_badge}</span></div>
                    </div>
                  </div>
                </div>
                """
            )

            c_q1, c_q2 = st.columns(2)
            with c_q1:
                st.slider("Hour", 0, 23, value=chosen["hour"], key=h_key)
            with c_q2:
                st.slider(
                    "Temp (°C)", 2.0, 40.0, value=float(chosen["temp"]), step=0.5, key=t_key
                )

            c_q3, c_q4 = st.columns(2)
            with c_q3:
                st.selectbox(
                    "Weather",
                    options=[1, 2, 3, 4],
                    index=chosen["weather"] - 1,
                    format_func=lambda k: {1: "1 Clear", 2: "2 Mist", 3: "3 Light Rain", 4: "4 Severe"}[k],
                    key=w_key,
                )
            with c_q4:
                st.selectbox(
                    "Day Type",
                    options=[1, 0],
                    index=0 if chosen["workingday"] == 1 else 1,
                    format_func=lambda k: "Working Day" if k == 1 else "Weekend / Off",
                    key=wk_key,
                )


def render_demand_explorer(train_df: pd.DataFrame) -> None:
    """Section 2: Interactive exploration of calendar, seasonal, and weather patterns."""
    with st.container(border=True):
        st.markdown("#### Explore Historical Demand Patterns")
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
                color_discrete_map={"2011": "#94a3b8", "2012": "#4b6fe0"},
                category_orders={"Month": list(month_names.values())},
                labels={"count": "Avg Rentals / Hour"},
                title="Monthly Average Demand (2011 vs. 2012)",
            )
            apply_bento_plotly_theme(fig_month, height=340)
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
                color_discrete_sequence=["#4b6fe0", "#6b87ea", "#f59e0b", "#dc2626"],
                labels={"weather_label": "Weather Condition", "mean_count": "Avg Rentals / Hour"},
                title="Demand by Weather Code (with Sample Counts)",
            )
            fig_w.update_traces(textposition="outside", showlegend=False)
            fig_w.update_yaxes(range=[0, max(w_df["mean_count"].max() * 1.24, 50)])
            apply_bento_plotly_theme(fig_w, height=340)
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
            labels={"x": "Hour of Day (0–23)", "y": "Day of Week", "color": "Avg Rentals"},
            title="Hourly Demand Heatmap (Day of Week vs. Hour)",
        )
        fig_heat.update_xaxes(dtick=1)
        apply_bento_plotly_theme(fig_heat, height=340)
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
                opacity=0.45,
                color_discrete_map={
                    "Working Day": "#4b6fe0",
                    "Non-Working Day": "#16a34a",
                },
                labels={"temp": "Temperature (°C)", "count": "Hourly Rentals"},
                title="Temperature vs. Hourly Rentals",
            )
            apply_bento_plotly_theme(fig_temp, height=320)
            st.plotly_chart(fig_temp, use_container_width=True)

    with col_b2:
        with st.container(border=True):
            sample_hum = df_ex.sample(min(len(df_ex), 1400), random_state=42)
            fig_hum = px.scatter(
                sample_hum,
                x="humidity",
                y="count",
                color="weather_label",
                opacity=0.45,
                color_discrete_sequence=["#4b6fe0", "#6b87ea", "#f59e0b", "#dc2626"],
                labels={"humidity": "Relative Humidity (%)", "count": "Hourly Rentals"},
                title="Humidity vs. Hourly Rentals",
            )
            apply_bento_plotly_theme(fig_hum, height=320)
            st.plotly_chart(fig_hum, use_container_width=True)


def render_prediction_studio(pipeline, train_df: pd.DataFrame) -> None:
    """Section 3: Full interactive what-if prediction studio powered by the saved model."""
    render_html(
        """
        <div class="cs-banner">
          <strong>User-Controlled What-If Prediction Studio:</strong> Estimates city-wide hourly rentals using our saved
          <strong>Gradient Boosting (Log Target)</strong> pipeline for the inputs you configure below.
          Not a live feed and does not pull live weather forecasts.
        </div>
        """
    )

    left_col, right_col = st.columns([1.1, 1.0], gap="medium")

    with left_col:
        with st.container(border=True):
            st.markdown("#### Configure Scenario Inputs")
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
                    "Caution: Weather category 4 has only 1 training record (`n=1`). Treat this estimate cautiously."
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
                    "Note: Training data covers 2011–2012; years beyond 2012 follow the 2012 ridership regime."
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
    st.session_state["studio_preview_dt"] = dt_str
    st.session_state["studio_last_input"] = scenario_row

    pred_count = predict_single_hour(pipeline, scenario_row)
    badge_text, badge_cls = demand_regime_badge(pred_count)
    hist_median = float(train_df["count"].median())
    hist_p95 = float(train_df["count"].quantile(0.95))
    ratio_vs_median = pred_count / hist_median if hist_median > 0 else 1.0

    day_rows = []
    for hr in range(24):
        r = dict(scenario_row)
        r["datetime"] = datetime(
            selected_date.year, selected_date.month, selected_date.day, hr, 0, 0
        ).strftime("%Y-%m-%d %H:%M:%S")
        day_rows.append(r)
    day_df = pd.DataFrame(day_rows)[RAW_INPUT_COLUMNS]
    day_preds = clip_predictions(pipeline.predict(day_df))
    curve_df = pd.DataFrame({"hour": list(range(24)), "predicted_count": day_preds})
    day_peak_hr = int(curve_df.loc[curve_df["predicted_count"].idxmax(), "hour"])
    day_peak_val = float(curve_df["predicted_count"].max())

    with right_col:
        with st.container(border=True):
            st.markdown("#### Predicted Demand Output")
            render_html(
                f"""
                <div style="background:linear-gradient(135deg var(--in-oklab), #eff6ff, #f5f3ff);border:1px solid #dbeafe;border-radius:16px;padding:1.1rem 1.25rem;margin-bottom:0.85rem;">
                  <div style="font-size:0.78rem;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;color:#3b5bdb;">Gradient Boosting Estimate</div>
                  <div style="font-size:2.6rem;font-weight:800;color:#0f172a;line-height:1.1;margin:0.25rem 0;">
                    {pred_count:,.0f} <span style="font-size:1.1rem;font-weight:600;color:#475569;">rentals / hour</span>
                  </div>
                  <div style="margin:0.55rem 0;">
                    <span class="cs-badge {badge_cls}">{badge_text}</span>
                    <span class="cs-badge" style="margin-left:0.35rem;">{ratio_vs_median:.2f}× median</span>
                  </div>
                  <div style="font-size:0.84rem;color:#334155;margin-top:0.55rem;">
                    <strong>Timestamp:</strong> {dt_str} ({selected_date.strftime('%A')})<br/>
                    <strong>Same-Day Peak:</strong> {day_peak_hr:02d}:00 (~{day_peak_val:,.0f}/hr) | <strong>Hist. 95th pct:</strong> {hist_p95:.0f}/hr
                  </div>
                </div>
                """
            )

            fig_24 = go.Figure()
            fig_24.add_trace(
                go.Scatter(
                    x=curve_df["hour"],
                    y=curve_df["predicted_count"],
                    mode="lines+markers",
                    name="24h What-If Curve",
                    line=dict(color="#4b6fe0", width=3),
                    fill="tozeroy",
                    fillcolor="rgba(75, 111, 224, 0.14)",
                )
            )
            fig_24.add_trace(
                go.Scatter(
                    x=[selected_hour],
                    y=[pred_count],
                    mode="markers",
                    name=f"Selected ({selected_hour:02d}:00)",
                    marker=dict(color="#16a34a", size=12, line=dict(color="#ffffff", width=2)),
                )
            )
            fig_24.update_layout(
                title=f"24-Hour Curve for {selected_date} (Fixed Weather)",
                xaxis_title="Hour of Day (0–23)",
                yaxis_title="Predicted Rentals",
            )
            fig_24.update_xaxes(dtick=2)
            apply_bento_plotly_theme(fig_24, height=305)
            st.plotly_chart(fig_24, use_container_width=True)


def render_model_intelligence(data: dict[str, Any]) -> None:
    """Section 4: Model comparison, validation splits, residuals, and feature importance."""
    comp_df: pd.DataFrame = data["comparison_df"]
    ablation_df: pd.DataFrame = data["ablation_df"]
    val_preds_df: pd.DataFrame = data["val_preds_df"]
    segment_df: pd.DataFrame = data["segment_df"]
    importance_df: pd.DataFrame = data["importance_df"]
    metadata: dict[str, Any] = data["metadata"]
    winner_name = metadata["winner_model"]

    with st.container(border=True):
        render_html(
            f"""
            <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:0.75rem;">
              <div>
                <div style="font-size:0.76rem;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;color:#3b5bdb;">Selected Model</div>
                <div style="font-size:1.3rem;font-weight:800;color:#0f172a;">{winner_name}</div>
                <div style="font-size:0.88rem;color:#475569;">
                  #1 on Days 15–19 split (RMSLE <strong>{metadata['primary_split']['winner_val_rmsle']:.4f}</strong>, MAE <strong>{metadata['primary_split']['winner_val_mae']:.2f}</strong>) &amp;
                  Chronological forward split (RMSLE <strong>{metadata['chronological_split']['winner_val_rmsle']:.4f}</strong>).
                </div>
              </div>
              <span class="cs-badge cs-badge-emerald">✓ Active Deployment Model</span>
            </div>
            """
        )

        split_choice = st.radio(
            "Validation Experiment Split",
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
    split_df["status"] = np.where(
        split_df["model"] == winner_name,
        "★ Chosen Model",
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
                    "★ Chosen Model": "#16a34a",
                    "Candidate": "#4b6fe0",
                    "Baseline": "#94a3b8",
                },
                labels={"val_rmsle": "Validation RMSLE (Lower is Better)", "model": ""},
                title="Validation RMSLE Comparison",
            )
            fig_rmsle.update_traces(textposition="outside")
            fig_rmsle.update_yaxes(autorange="reversed")
            fig_rmsle.update_xaxes(range=[0, split_df["val_rmsle"].max() * 1.18])
            apply_bento_plotly_theme(fig_rmsle, height=400)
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
                    "★ Chosen Model": "#16a34a",
                    "Candidate": "#6b87ea",
                    "Baseline": "#94a3b8",
                },
                labels={"val_mae": "Validation MAE (Bikes / Hour)", "model": ""},
                title="Validation MAE Comparison",
            )
            fig_mae.update_traces(textposition="outside")
            fig_mae.update_yaxes(autorange="reversed")
            fig_mae.update_xaxes(range=[0, split_df["val_mae"].max() * 1.18])
            apply_bento_plotly_theme(fig_mae, height=400)
            st.plotly_chart(fig_mae, use_container_width=True)

    with st.container(border=True):
        st.markdown("#### Full Validation Scoreboard")
        display_cols = [
            "status",
            "model",
            "target_mode",
            "train_rmsle",
            "val_rmsle",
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
                    "val_mae": "Val MAE",
                    "val_rmse": "Val RMSE",
                    "raw_negative_preds": "Raw Negatives",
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
                opacity=0.35,
                color_discrete_sequence=["#4b6fe0"],
                labels={"count": "Actual Rentals", "predicted": "Predicted Rentals"},
                title=f"Predicted vs. Actual ({winner_name})",
            )
            fig_pva.add_trace(
                go.Scatter(
                    x=[0, max_axis],
                    y=[0, max_axis],
                    mode="lines",
                    name="Perfect (y = x)",
                    line=dict(color="#dc2626", dash="dash", width=2),
                )
            )
            apply_bento_plotly_theme(fig_pva, height=340)
            st.plotly_chart(fig_pva, use_container_width=True)

    with d2:
        with st.container(border=True):
            fig_res = px.histogram(
                val_preds_df,
                x="residual",
                nbins=50,
                color_discrete_sequence=["#6b87ea"],
                labels={"residual": "Residual (Actual - Predicted)"},
                title="Validation Residuals Distribution",
            )
            fig_res.add_vline(x=0, line_dash="dash", line_color="#dc2626")
            apply_bento_plotly_theme(fig_res, height=340)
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
                color_discrete_map={"demand_regime": "#4b6fe0", "weather": "#f59e0b"},
                labels={"rmsle": "Validation RMSLE", "segment": "", "segment_group": "Segment"},
                title="Segment Error Breakdown",
            )
            fig_seg.update_traces(textposition="outside")
            fig_seg.update_yaxes(autorange="reversed")
            fig_seg.update_xaxes(range=[0, seg_view["rmsle"].max() * 1.28])
            apply_bento_plotly_theme(fig_seg, height=340)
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
                labels={"importance_mean": "RMSLE Impact When Permuted", "feature": "Input Column"},
                title="Permutation Feature Importance",
            )
            fig_imp.update_yaxes(autorange="reversed")
            apply_bento_plotly_theme(fig_imp, height=340)
            st.plotly_chart(fig_imp, use_container_width=True)

    with st.expander("View Correlated Input Check (`temp` vs. `atemp` Ablation)"):
        st.caption(
            "Because `temp` and `atemp` correlate at 0.985, we benchmarked Log-Target models with and without `atemp`."
        )
        st.dataframe(ablation_df, use_container_width=True, hide_index=True)


def main() -> None:
    inject_bento_glass_css()
    data = load_dashboard_data()
    pipeline = load_saved_pipeline()

    render_sidebar(data["metadata"], data["audit"])
    render_hero_and_strip(data)

    tab_cc, tab_de, tab_ps, tab_mi = st.tabs(
        [
            "Command Center",
            "Demand Explorer",
            "Prediction Studio",
            "Model Intelligence",
        ]
    )

    with tab_cc:
        render_command_center(data, pipeline)
    with tab_de:
        render_demand_explorer(data["train_df"])
    with tab_ps:
        render_prediction_studio(pipeline, data["train_df"])
    with tab_mi:
        render_model_intelligence(data)


if __name__ == "__main__":
    main()
