"""CycleSense Interactive White-Themed Glassmorphism Dashboard (Phase 7)."""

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

# Ensure pickled custom transformer and target inverse function resolve in fresh processes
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
    page_title="CycleSense — Urban Mobility Intelligence",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_white_glass_css() -> None:
    """Apply accessible light/white glassmorphism design tokens and frosted glass surfaces."""
    st.markdown(
        """
        <style>
        :root {
          color-scheme: light;
          --in-oklab: ;
          --cs-text-primary: #0f172a;
          --cs-text-secondary: #334155;
          --cs-text-muted: #475569;
          --cs-cyan: #0284c7;
          --cs-cyan-bright: #06b6d4;
          --cs-violet: #7c3aed;
          --cs-emerald: #059669;
          --cs-amber: #b45309;
          --cs-glass-bg: rgba(255, 255, 255, 0.76);
          --cs-glass-bg-strong: rgba(255, 255, 255, 0.88);
          --cs-glass-border: rgba(148, 163, 184, 0.42);
          --cs-glass-highlight: rgba(255, 255, 255, 0.96);
          --cs-shadow-soft: 0 10px 30px rgba(15, 23, 42, 0.06), 0 1px 3px rgba(15, 23, 42, 0.05);
          --cs-shadow-hover: 0 14px 36px rgba(2, 132, 199, 0.12), 0 4px 12px rgba(124, 58, 237, 0.08);
          --cs-radius: 18px;
        }

        @supports (background: linear-gradient(in oklab, white, black)) {
          :root {
            --in-oklab: in oklab;
          }
        }

        /* Airy bright white-glass canvas with subtle cyan & lavender ambient glow */
        .stApp {
          background-color: #f8fafc;
          background-image:
            radial-gradient(circle at 8% 12%, rgba(6, 182, 212, 0.14), transparent 36%),
            radial-gradient(circle at 92% 10%, rgba(124, 58, 237, 0.12), transparent 34%),
            radial-gradient(circle at 50% 95%, rgba(14, 165, 233, 0.10), transparent 45%),
            linear-gradient(135deg var(--in-oklab), #ffffff 0%, #f1f7ff 52%, #f7f3ff 100%);
          background-attachment: fixed;
          color: var(--cs-text-primary);
        }

        /* Keep sidebar frosted white and crisp */
        section[data-testid="stSidebar"] {
          background: rgba(255, 255, 255, 0.78);
          backdrop-filter: blur(18px) saturate(160%);
          -webkit-backdrop-filter: blur(18px) saturate(160%);
          border-right: 1px solid var(--cs-glass-border);
        }

        /* Hero & Glass Cards */
        .cs-glass-hero {
          background: var(--cs-glass-bg-strong);
          backdrop-filter: blur(22px) saturate(170%);
          -webkit-backdrop-filter: blur(22px) saturate(170%);
          border: 1px solid var(--cs-glass-border);
          box-shadow: var(--cs-shadow-soft), inset 0 1px 0 var(--cs-glass-highlight);
          border-radius: 22px;
          padding: 1.4rem 1.75rem;
          margin-bottom: 1.15rem;
        }

        .cs-glass-card {
          background: var(--cs-glass-bg);
          backdrop-filter: blur(18px) saturate(160%);
          -webkit-backdrop-filter: blur(18px) saturate(160%);
          border: 1px solid var(--cs-glass-border);
          box-shadow: var(--cs-shadow-soft), inset 0 1px 0 var(--cs-glass-highlight);
          border-radius: var(--cs-radius);
          padding: 1.1rem 1.25rem;
          margin-bottom: 0.9rem;
        }

        @media (prefers-reduced-motion: no-preference) {
          .cs-glass-card {
            transition: transform 0.2s ease, box-shadow 0.2s ease;
          }
          .cs-glass-card:hover {
            transform: translateY(-2px);
            box-shadow: var(--cs-shadow-hover), inset 0 1px 0 var(--cs-glass-highlight);
          }
        }

        .cs-eyebrow {
          font-size: 0.78rem;
          font-weight: 700;
          letter-spacing: 0.08em;
          text-transform: uppercase;
          color: var(--cs-cyan);
          margin-bottom: 0.3rem;
        }

        .cs-hero-title {
          font-size: 1.85rem;
          font-weight: 800;
          color: var(--cs-text-primary);
          margin: 0 0 0.35rem 0;
          line-height: 1.2;
        }

        .cs-hero-subtitle {
          font-size: 0.96rem;
          color: var(--cs-text-secondary);
          margin: 0;
          line-height: 1.5;
        }

        .cs-kpi-label {
          font-size: 0.78rem;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 0.05em;
          color: var(--cs-text-muted);
          margin-bottom: 0.35rem;
        }

        .cs-kpi-value {
          font-size: 1.7rem;
          font-weight: 800;
          color: var(--cs-text-primary);
          line-height: 1.15;
          margin-bottom: 0.25rem;
        }

        .cs-kpi-note {
          font-size: 0.84rem;
          color: var(--cs-text-secondary);
        }

        .cs-badge {
          display: inline-flex;
          align-items: center;
          gap: 0.35rem;
          padding: 0.24rem 0.68rem;
          border-radius: 999px;
          font-size: 0.78rem;
          font-weight: 700;
          border: 1px solid rgba(2, 132, 199, 0.35);
          background: rgba(224, 242, 254, 0.85);
          color: #075985;
        }

        .cs-badge-violet {
          border-color: rgba(124, 58, 237, 0.35);
          background: rgba(237, 233, 254, 0.88);
          color: #5b21b6;
        }

        .cs-badge-emerald {
          border-color: rgba(5, 150, 105, 0.35);
          background: rgba(209, 250, 229, 0.88);
          color: #065f46;
        }

        .cs-badge-amber {
          border-color: rgba(180, 83, 9, 0.35);
          background: rgba(254, 243, 199, 0.9);
          color: #92400e;
        }

        .cs-banner {
          background: rgba(255, 255, 255, 0.82);
          backdrop-filter: blur(14px);
          border-left: 4px solid var(--cs-cyan);
          border-top: 1px solid var(--cs-glass-border);
          border-right: 1px solid var(--cs-glass-border);
          border-bottom: 1px solid var(--cs-glass-border);
          border-radius: 12px;
          padding: 0.85rem 1.05rem;
          margin: 0.6rem 0 1rem 0;
          color: var(--cs-text-secondary);
          font-size: 0.9rem;
        }

        /* Glassy Streamlit Tabs */
        .stTabs [data-baseweb="tab-list"] {
          gap: 0.5rem;
          background: rgba(255, 255, 255, 0.65);
          backdrop-filter: blur(16px);
          padding: 0.4rem;
          border-radius: 16px;
          border: 1px solid var(--cs-glass-border);
          box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
        }

        .stTabs [data-baseweb="tab"] {
          border-radius: 12px;
          padding: 0.55rem 1.05rem;
          font-weight: 600;
          color: var(--cs-text-secondary);
          background: transparent;
        }

        .stTabs [aria-selected="true"] {
          background: #ffffff !important;
          color: var(--cs-cyan) !important;
          box-shadow: 0 4px 12px rgba(2, 132, 199, 0.14);
          border: 1px solid rgba(2, 132, 199, 0.28);
        }

        /* Style Plotly containers inside soft glass panels */
        div[data-testid="stPlotlyChart"] {
          background: rgba(255, 255, 255, 0.72);
          backdrop-filter: blur(16px);
          border: 1px solid var(--cs-glass-border);
          border-radius: var(--cs-radius);
          padding: 0.65rem 0.75rem;
          box-shadow: var(--cs-shadow-soft);
        }

        /* Forced Colors / Windows High Contrast compatibility */
        @media (forced-colors: active) {
          .cs-glass-hero,
          .cs-glass-card,
          .cs-banner,
          div[data-testid="stPlotlyChart"],
          .stTabs [data-baseweb="tab-list"] {
            border: 1px solid CanvasText !important;
            background: Canvas !important;
            color: CanvasText !important;
            box-shadow: none !important;
          }
          .cs-badge {
            border: 1px solid CanvasText !important;
          }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_saved_pipeline():
    """Load the persisted winning scikit-learn pipeline from models/cyclesense_pipeline.joblib."""
    model_path = MODELS_DIR / "cyclesense_pipeline.joblib"
    return joblib.load(model_path)


@st.cache_data
def load_dashboard_data() -> dict[str, Any]:
    """Load historical CSVs and verified Phase 1-6 evaluation outputs."""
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


def apply_light_plotly_theme(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply crisp light typography and transparent glass-friendly plot surfaces."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.45)",
        font=dict(color="#0f172a", size=12),
        title_font=dict(color="#0f172a", size=15),
        margin=dict(l=40, r=24, t=52, b=40),
        legend=dict(
            bgcolor="rgba(255,255,255,0.75)",
            bordercolor="rgba(148,163,184,0.35)",
            borderwidth=1,
        ),
        hoverlabel=dict(bgcolor="#ffffff", font_color="#0f172a"),
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.24)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.24)", zeroline=False)
    return fig


def kpi_card(label: str, value: str, note: str, badge_html: str = "") -> None:
    """Render an accessible white glass KPI card."""
    st.markdown(
        f"""
        <div class="cs-glass-card">
          <div class="cs-kpi-label">{label}</div>
          <div class="cs-kpi-value">{value}</div>
          <div class="cs-kpi-note">{note}</div>
          {f'<div style="margin-top:0.55rem">{badge_html}</div>' if badge_html else ''}
        </div>
        """,
        unsafe_allow_html=True,
    )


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
    pred = float(clip_predictions(pipeline.predict(df_row))[0])
    return pred


def render_sidebar(metadata: dict[str, Any], audit: dict[str, Any]) -> None:
    """Render compact project metadata and scope guardrails in the frosted sidebar."""
    with st.sidebar:
        st.markdown(
            """
            <div class="cs-glass-card">
              <div class="cs-eyebrow">Active Pipeline</div>
              <div style="font-size:1.1rem;font-weight:800;color:#0f172a;">Gradient Boosting (Log Target)</div>
              <div style="margin-top:0.45rem;">
                <span class="cs-badge cs-badge-emerald">✓ Selected Winner</span>
              </div>
              <p style="margin-top:0.65rem;font-size:0.86rem;color:#334155;margin-bottom:0;">
                Validation RMSLE: <strong>0.3060</strong><br/>
                Validation MAE: <strong>28.15</strong> / hr<br/>
                Validation RMSE: <strong>46.32</strong> / hr<br/>
                Chronological RMSLE: <strong>0.3275</strong>
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="cs-glass-card">
              <div class="cs-eyebrow">Dataset & Leakage Rule</div>
              <p style="font-size:0.85rem;color:#334155;margin-bottom:0.4rem;">
                <strong>Source:</strong> Capital Bikeshare (Washington, D.C., 2011–2012)<br/>
                <strong>Train Rows:</strong> {audit['shapes']['train'][0]:,} hours<br/>
                <strong>Test Rows:</strong> {audit['shapes']['test'][0]:,} hours (hidden labels)
              </p>
              <p style="font-size:0.82rem;color:#475569;margin-bottom:0;">
                <strong>Leakage Guard:</strong> <code>casual</code>, <code>registered</code>, and <code>count</code> are excluded from predictors.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="cs-glass-card">
              <div class="cs-eyebrow">Scope Boundaries</div>
              <ul style="font-size:0.82rem;color:#334155;padding-left:1.1rem;margin:0;">
                <li>City-wide hourly total demand only (no station IDs).</li>
                <li>User-entered what-if conditions (no live weather API).</li>
                <li>Weather code 4 has only 1 training record; treat cautiously.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_command_center(
    train_df: pd.DataFrame,
    metadata: dict[str, Any],
    pipeline,
) -> None:
    """Section 1: Project overview, KPIs, hourly trend, and quick forecast preview."""
    st.markdown("### 1. Command Center")
    st.caption(
        "Historical Washington, D.C. bicycle rental overview paired with our saved Gradient Boosting demand engine."
    )

    col_f1, col_f2 = st.columns([2, 1])
    min_d = train_df["datetime"].min().date()
    max_d = train_df["datetime"].max().date()
    with col_f1:
        date_range = st.date_input(
            "Filter Historical Date Range",
            value=(min_d, max_d),
            min_value=min_d,
            max_value=max_d,
            key="cc_dates",
        )
    with col_f2:
        day_filter = st.radio(
            "Day Type Filter",
            options=["All Days", "Working Day", "Non-Working Day"],
            horizontal=True,
            key="cc_day_type",
        )

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = date_range
    else:
        start_d, end_d = min_d, max_d

    filtered = train_df[
        (train_df["datetime"].dt.date >= start_d)
        & (train_df["datetime"].dt.date <= end_d)
    ]
    if day_filter != "All Days":
        filtered = filtered[filtered["day_type"] == day_filter]

    if filtered.empty:
        st.warning("No historical hours match the selected filters. Adjust the date range or day type.")
        return

    hourly_means = filtered.groupby("hour", as_index=False)["count"].mean()
    peak_row = hourly_means.loc[hourly_means["count"].idxmax()]

    # Representative next-hour benchmark from current Studio state or default morning rush
    sample_dt = st.session_state.get("studio_preview_dt", "2012-06-15 08:00:00")
    sample_input = st.session_state.get(
        "studio_last_input",
        {
            "datetime": "2012-06-15 08:00:00",
            "season": 2,
            "holiday": 0,
            "workingday": 1,
            "weather": 1,
            "temp": 24.6,
            "atemp": 28.03,
            "humidity": 55.0,
            "windspeed": 12.0,
        },
    )
    sample_pred = predict_single_hour(pipeline, sample_input)
    badge_text, badge_cls = demand_regime_badge(sample_pred)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi_card(
            "Historical Hours Shown",
            f"{len(filtered):,}",
            f"From {start_d} to {end_d}",
            '<span class="cs-badge">📊 Real Historical Data</span>',
        )
    with k2:
        kpi_card(
            "Mean / Median Rentals",
            f"{filtered['count'].mean():.1f} / hr",
            f"Median: {filtered['count'].median():.0f} | 95th pct: {filtered['count'].quantile(0.95):.0f}",
            '<span class="cs-badge">🚲 City-Wide Total</span>',
        )
    with k3:
        kpi_card(
            "Average Peak Hour",
            f"{int(peak_row['hour']):02d}:00",
            f"Mean demand: {peak_row['count']:.1f} rentals/hr",
            '<span class="cs-badge cs-badge-violet">⏱ Rush / Peak</span>',
        )
    with k4:
        kpi_card(
            "Active What-If Forecast",
            f"{sample_pred:.0f} / hr",
            f"Scenario: {sample_dt}",
            f'<span class="cs-badge {badge_cls}">{badge_text}</span>',
        )

    # Interactive hourly trend
    if day_filter == "All Days":
        trend = (
            filtered.groupby(["hour", "day_type"], as_index=False)["count"]
            .mean()
            .rename(columns={"count": "avg_count"})
        )
        fig = px.line(
            trend,
            x="hour",
            y="avg_count",
            color="day_type",
            markers=True,
            color_discrete_map={
                "Working Day": "#0284c7",
                "Non-Working Day": "#7c3aed",
            },
            labels={
                "hour": "Hour of Day (0–23)",
                "avg_count": "Average Rentals / Hour",
                "day_type": "Day Type",
            },
            title="Hourly Rental Profile (Historical Working vs. Non-Working Pattern)",
        )
    else:
        trend = (
            filtered.groupby("hour", as_index=False)["count"]
            .mean()
            .rename(columns={"count": "avg_count"})
        )
        fig = px.area(
            trend,
            x="hour",
            y="avg_count",
            markers=True,
            color_discrete_sequence=["#0284c7"],
            labels={
                "hour": "Hour of Day (0–23)",
                "avg_count": "Average Rentals / Hour",
            },
            title=f"Hourly Rental Profile — {day_filter}",
        )
    fig.update_xaxes(dtick=1)
    apply_light_plotly_theme(fig, height=400)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        """
        <div class="cs-banner">
          <strong>Interpretation Note:</strong> Historical metrics above summarize real Capital Bikeshare records (2011–2012).
          Use <strong>Prediction Studio</strong> to configure custom date, hour, and weather conditions for what-if estimates.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_demand_explorer(train_df: pd.DataFrame) -> None:
    """Section 2: Interactive exploration of calendar, seasonal, and weather patterns."""
    st.markdown("### 2. Demand Explorer")
    st.caption(
        "Slice historical demand patterns across year, season, weather condition, and day type."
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
        st.warning("No rows match these explorer filters. Please widen your selection.")
        return

    col_left, col_right = st.columns(2)

    with col_left:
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
            color_discrete_map={"2011": "#64748b", "2012": "#0284c7"},
            category_orders={"Month": list(month_names.values())},
            labels={"count": "Avg Rentals / Hour"},
            title="Monthly Average Demand (2011 vs. 2012)",
        )
        apply_light_plotly_theme(fig_month, height=370)
        st.plotly_chart(fig_month, use_container_width=True)

    with col_right:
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
            color_discrete_sequence=["#06b6d4", "#0284c7", "#7c3aed", "#be123c"],
            labels={"weather_label": "Weather Condition", "mean_count": "Avg Rentals / Hour"},
            title="Average Demand by Weather Category (with Record Counts)",
        )
        fig_w.update_traces(textposition="outside", showlegend=False)
        fig_w.update_yaxes(range=[0, max(w_df["mean_count"].max() * 1.22, 50)])
        apply_light_plotly_theme(fig_w, height=370)
        st.plotly_chart(fig_w, use_container_width=True)

    # Hour x Weekday Heatmap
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
        color_continuous_scale="Teal",
        labels={"x": "Hour of Day (0–23)", "y": "Day of Week", "color": "Avg Rentals"},
        title="Hourly Demand Heatmap (Day of Week vs. Hour)",
    )
    fig_heat.update_xaxes(dtick=1)
    apply_light_plotly_theme(fig_heat, height=360)
    st.plotly_chart(fig_heat, use_container_width=True)

    # Temperature vs Humidity relationship
    col_b1, col_b2 = st.columns(2)
    with col_b1:
        sample_scatter = df_ex.sample(min(len(df_ex), 1500), random_state=42)
        fig_temp = px.scatter(
            sample_scatter,
            x="temp",
            y="count",
            color="day_type",
            opacity=0.45,
            color_discrete_map={
                "Working Day": "#0284c7",
                "Non-Working Day": "#7c3aed",
            },
            labels={"temp": "Temperature (°C)", "count": "Hourly Rentals"},
            title="Temperature vs. Hourly Rentals (Sampled Records)",
        )
        apply_light_plotly_theme(fig_temp, height=340)
        st.plotly_chart(fig_temp, use_container_width=True)

    with col_b2:
        sample_hum = df_ex.sample(min(len(df_ex), 1500), random_state=42)
        fig_hum = px.scatter(
            sample_hum,
            x="humidity",
            y="count",
            color="weather_label",
            opacity=0.45,
            color_discrete_sequence=["#06b6d4", "#0284c7", "#7c3aed", "#be123c"],
            labels={"humidity": "Relative Humidity (%)", "count": "Hourly Rentals"},
            title="Humidity vs. Hourly Rentals (Sampled Records)",
        )
        apply_light_plotly_theme(fig_hum, height=340)
        st.plotly_chart(fig_hum, use_container_width=True)


def render_prediction_studio(pipeline, train_df: pd.DataFrame) -> None:
    """Section 3: Interactive what-if prediction studio powered by the saved pipeline."""
    st.markdown("### 3. Prediction Studio")
    st.markdown(
        """
        <div class="cs-banner">
          <strong>User-Controlled What-If Estimator:</strong> Forecasts city-wide hourly rentals using our saved
          <strong>Gradient Boosting (Log Target)</strong> pipeline for the inputs you choose below.
          This is not a live feed and does not pull live weather forecasts.
        </div>
        """,
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns([1.15, 1.0], gap="large")

    with left_col:
        st.markdown("#### Scenario Inputs")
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
                help="Unchecked automatically on weekends or holidays; toggle to simulate either case.",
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
                "Caution: Weather category 4 has only 1 historical training record (`n=1`). Treat this estimate cautiously."
            )

        t_col, a_col = st.columns(2)
        with t_col:
            temp_val = st.slider(
                "Temperature (°C)", min_value=0.0, max_value=42.0, value=24.6, step=0.5, key="ps_temp"
            )
        with a_col:
            sync_atemp = st.checkbox(
                "Match feels-like temp to actual temp", value=False, key="ps_sync_atemp"
            )
            atemp_val = (
                temp_val
                if sync_atemp
                else st.slider(
                    "Feels-Like Temp (°C)",
                    min_value=0.0,
                    max_value=46.0,
                    value=28.0,
                    step=0.5,
                    key="ps_atemp",
                )
            )

        hum_col, wind_col = st.columns(2)
        with hum_col:
            humidity_val = st.slider(
                "Relative Humidity (%)", min_value=0, max_value=100, value=55, key="ps_humidity"
            )
        with wind_col:
            windspeed_val = st.slider(
                "Wind Speed (km/h)", min_value=0.0, max_value=57.0, value=12.0, step=0.5, key="ps_wind"
            )

        if selected_date.year not in (2011, 2012):
            st.caption(
                "Note: Historical training data spans 2011–2012; years beyond 2012 follow the 2012 ridership regime."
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

    # Generate full 24-hour curve for the chosen date & weather conditions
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
        st.markdown("#### Forecast Output")
        st.markdown(
            f"""
            <div class="cs-glass-hero" style="margin-bottom:0.9rem;">
              <div class="cs-eyebrow">Estimated Hourly Demand</div>
              <div style="font-size:2.65rem;font-weight:800;color:#0f172a;line-height:1.1;">
                {pred_count:,.0f} <span style="font-size:1.15rem;font-weight:600;color:#334155;">rentals / hour</span>
              </div>
              <div style="margin-top:0.65rem;">
                <span class="cs-badge {badge_cls}">{badge_text}</span>
                <span class="cs-badge" style="margin-left:0.35rem;">{ratio_vs_median:.2f}× historical median</span>
              </div>
              <p style="margin-top:0.85rem;font-size:0.88rem;color:#334155;margin-bottom:0;">
                <strong>Selected Timestamp:</strong> {dt_str} ({selected_date.strftime('%A')})<br/>
                <strong>Historical Reference:</strong> Median = {hist_median:.0f}/hr | 95th pct = {hist_p95:.0f}/hr<br/>
                <strong>Same-Day Predicted Peak:</strong> {day_peak_hr:02d}:00 (~{day_peak_val:,.0f} rentals/hr)
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        fig_24 = go.Figure()
        fig_24.add_trace(
            go.Scatter(
                x=curve_df["hour"],
                y=curve_df["predicted_count"],
                mode="lines+markers",
                name="24h What-If Curve",
                line=dict(color="#0284c7", width=3),
                fill="tozeroy",
                fillcolor="rgba(6, 182, 212, 0.14)",
            )
        )
        fig_24.add_trace(
            go.Scatter(
                x=[selected_hour],
                y=[pred_count],
                mode="markers",
                name=f"Selected ({selected_hour:02d}:00)",
                marker=dict(color="#7c3aed", size=13, line=dict(color="#ffffff", width=2)),
            )
        )
        fig_24.update_layout(
            title=f"24-Hour Forecast Curve for {selected_date} (Fixed Entered Weather)",
            xaxis_title="Hour of Day (0–23)",
            yaxis_title="Predicted Rentals / Hour",
        )
        fig_24.update_xaxes(dtick=2)
        apply_light_plotly_theme(fig_24, height=340)
        st.plotly_chart(fig_24, use_container_width=True)


def render_model_intelligence(data: dict[str, Any]) -> None:
    """Section 4: Model comparison, validation splits, residuals, and feature importance."""
    st.markdown("### 4. Model Intelligence")
    st.caption(
        "Evidence from our controlled baseline and five-model evaluation across primary and forward-in-time validation."
    )

    comp_df: pd.DataFrame = data["comparison_df"]
    ablation_df: pd.DataFrame = data["ablation_df"]
    val_preds_df: pd.DataFrame = data["val_preds_df"]
    segment_df: pd.DataFrame = data["segment_df"]
    importance_df: pd.DataFrame = data["importance_df"]
    metadata: dict[str, Any] = data["metadata"]
    winner_name = metadata["winner_model"]

    st.markdown(
        f"""
        <div class="cs-glass-card">
          <div class="cs-eyebrow">Model Selection Decision</div>
          <div style="display:flex;flex-wrap:wrap;align-items:center;gap:0.6rem;margin-bottom:0.4rem;">
            <span style="font-size:1.25rem;font-weight:800;color:#0f172a;">{winner_name}</span>
            <span class="cs-badge cs-badge-emerald">✓ Chosen Deployment Model</span>
          </div>
          <p style="font-size:0.9rem;color:#334155;margin-bottom:0;">
            Outperformed all baselines and candidate models on every primary metric
            (<strong>RMSLE {metadata['primary_split']['winner_val_rmsle']:.4f}</strong>,
            <strong>MAE {metadata['primary_split']['winner_val_mae']:.2f}</strong>,
            <strong>RMSE {metadata['primary_split']['winner_val_rmse']:.2f}</strong>)
            and remained #1 in strict chronological forward validation
            (<strong>RMSLE {metadata['chronological_split']['winner_val_rmsle']:.4f}</strong>).
          </p>
        </div>
        """,
        unsafe_allow_html=True,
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

    c_chart1, c_chart2 = st.columns(2)
    with c_chart1:
        fig_rmsle = px.bar(
            split_df,
            x="val_rmsle",
            y="model",
            color="status",
            orientation="h",
            text=split_df["val_rmsle"].map(lambda v: f"{v:.4f}"),
            color_discrete_map={
                "★ Chosen Model": "#059669",
                "Candidate": "#0284c7",
                "Baseline": "#64748b",
            },
            labels={"val_rmsle": "Validation RMSLE (Lower is Better)", "model": ""},
            title="Validation RMSLE Across All Evaluated Models",
        )
        fig_rmsle.update_traces(textposition="outside")
        fig_rmsle.update_yaxes(autorange="reversed")
        fig_rmsle.update_xaxes(range=[0, split_df["val_rmsle"].max() * 1.18])
        apply_light_plotly_theme(fig_rmsle, height=440)
        st.plotly_chart(fig_rmsle, use_container_width=True)

    with c_chart2:
        fig_mae = px.bar(
            split_df,
            x="val_mae",
            y="model",
            color="status",
            orientation="h",
            text=split_df["val_mae"].map(lambda v: f"{v:.1f}"),
            color_discrete_map={
                "★ Chosen Model": "#059669",
                "Candidate": "#7c3aed",
                "Baseline": "#64748b",
            },
            labels={"val_mae": "Validation MAE (Rentals / Hour, Lower is Better)", "model": ""},
            title="Validation MAE Across All Evaluated Models",
        )
        fig_mae.update_traces(textposition="outside")
        fig_mae.update_yaxes(autorange="reversed")
        fig_mae.update_xaxes(range=[0, split_df["val_mae"].max() * 1.18])
        apply_light_plotly_theme(fig_mae, height=440)
        st.plotly_chart(fig_mae, use_container_width=True)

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

    # Diagnostic visuals for winner
    d1, d2 = st.columns(2)
    with d1:
        max_axis = float(max(val_preds_df["count"].max(), val_preds_df["predicted"].max()) * 1.04)
        fig_pva = px.scatter(
            val_preds_df,
            x="count",
            y="predicted",
            opacity=0.35,
            color_discrete_sequence=["#0284c7"],
            labels={"count": "Actual Rentals", "predicted": "Predicted Rentals"},
            title=f"Predicted vs. Actual on Days 15–19 ({winner_name})",
        )
        fig_pva.add_trace(
            go.Scatter(
                x=[0, max_axis],
                y=[0, max_axis],
                mode="lines",
                name="Perfect Match (y = x)",
                line=dict(color="#dc2626", dash="dash", width=2),
            )
        )
        apply_light_plotly_theme(fig_pva, height=370)
        st.plotly_chart(fig_pva, use_container_width=True)

    with d2:
        fig_res = px.histogram(
            val_preds_df,
            x="residual",
            nbins=50,
            color_discrete_sequence=["#7c3aed"],
            labels={"residual": "Residual (Actual - Predicted)"},
            title="Validation Residual Distribution (Centered Near Zero)",
        )
        fig_res.add_vline(x=0, line_dash="dash", line_color="#dc2626")
        apply_light_plotly_theme(fig_res, height=370)
        st.plotly_chart(fig_res, use_container_width=True)

    d3, d4 = st.columns(2)
    with d3:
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
            color_discrete_map={"demand_regime": "#0284c7", "weather": "#7c3aed"},
            labels={"rmsle": "Validation RMSLE", "segment": "", "segment_group": "Group"},
            title="Segment Error Breakdown (Commute Peak vs. Weather)",
        )
        fig_seg.update_traces(textposition="outside")
        fig_seg.update_yaxes(autorange="reversed")
        fig_seg.update_xaxes(range=[0, seg_view["rmsle"].max() * 1.28])
        apply_light_plotly_theme(fig_seg, height=370)
        st.plotly_chart(fig_seg, use_container_width=True)

    with d4:
        fig_imp = px.bar(
            importance_df,
            x="importance_mean",
            y="feature",
            error_x="importance_std",
            orientation="h",
            color_discrete_sequence=["#06b6d4"],
            labels={"importance_mean": "RMSLE Impact When Permuted", "feature": "Input Column"},
            title="Input Feature Importance (Permutation on Validation)",
        )
        fig_imp.update_yaxes(autorange="reversed")
        apply_light_plotly_theme(fig_imp, height=370)
        st.plotly_chart(fig_imp, use_container_width=True)

    with st.expander("View Correlated Input Check (`temp` vs. `atemp` Ablation)"):
        st.caption(
            "Because `temp` and `atemp` correlate at 0.985, we benchmarked Log-Target models with and without `atemp`."
        )
        st.dataframe(ablation_df, use_container_width=True, hide_index=True)


def main() -> None:
    inject_white_glass_css()
    data = load_dashboard_data()
    pipeline = load_saved_pipeline()

    render_sidebar(data["metadata"], data["audit"])

    st.markdown(
        """
        <div class="cs-glass-hero">
          <div class="cs-eyebrow">CycleSense · Urban Mobility Intelligence</div>
          <h1 class="cs-hero-title">Hourly Bicycle-Sharing Demand Forecasting</h1>
          <p class="cs-hero-subtitle">
            Historical pattern explorer and interactive what-if rental estimator built on Capital Bikeshare data (Washington, D.C., 2011–2012),
            powered by our validated <strong>Gradient Boosting (Log Target)</strong> pipeline.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_cc, tab_de, tab_ps, tab_mi = st.tabs(
        [
            "1. Command Center",
            "2. Demand Explorer",
            "3. Prediction Studio",
            "4. Model Intelligence",
        ]
    )

    with tab_cc:
        render_command_center(data["train_df"], data["metadata"], pipeline)
    with tab_de:
        render_demand_explorer(data["train_df"])
    with tab_ps:
        render_prediction_studio(pipeline, data["train_df"])
    with tab_mi:
        render_model_intelligence(data)


if __name__ == "__main__":
    main()
