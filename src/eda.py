"""Phase 2: Reproducible Exploratory Data Analysis (EDA) and static charts."""

from __future__ import annotations

import json
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    FIGURES_DIR,
    RAW_DATETIME_COLUMN,
    REPORTS_DIR,
    SEASON_LABELS,
    TARGET_COLUMN,
    WEATHER_LABELS,
)


def compute_eda_summary(train_df: pd.DataFrame) -> dict[str, Any]:
    """Compute descriptive EDA summaries on the training dataset."""
    df = train_df.copy()
    dt = pd.to_datetime(df[RAW_DATETIME_COLUMN])
    df["hour"] = dt.dt.hour
    df["month"] = dt.dt.month
    df["year"] = dt.dt.year
    df["weekday"] = dt.dt.dayofweek

    hourly_by_work = (
        df.groupby(["workingday", "hour"])[TARGET_COLUMN]
        .mean()
        .round(2)
        .unstack(0)
        .rename(columns={0: "non_working_day", 1: "working_day"})
    )

    monthly_avg = df.groupby("month")[TARGET_COLUMN].mean().round(2).to_dict()
    yearly_avg = df.groupby("year")[TARGET_COLUMN].mean().round(2).to_dict()
    season_avg = {
        SEASON_LABELS[int(k)]: round(float(v), 2)
        for k, v in df.groupby("season")[TARGET_COLUMN].mean().items()
    }

    weather_stats = {}
    for w_code, grp in df.groupby("weather"):
        weather_stats[int(w_code)] = {
            "label": WEATHER_LABELS.get(int(w_code), str(w_code)),
            "records": int(len(grp)),
            "mean_count": round(float(grp[TARGET_COLUMN].mean()), 2),
        }

    corr_cols = ["temp", "atemp", "humidity", "windspeed", TARGET_COLUMN]
    corr_matrix = df[corr_cols].corr(method="pearson")

    summary: dict[str, Any] = {
        "target_distribution": {
            "count_rows": int(len(df)),
            "mean": round(float(df[TARGET_COLUMN].mean()), 2),
            "median": round(float(df[TARGET_COLUMN].median()), 2),
            "std": round(float(df[TARGET_COLUMN].std()), 2),
            "min": int(df[TARGET_COLUMN].min()),
            "max": int(df[TARGET_COLUMN].max()),
            "p25": round(float(df[TARGET_COLUMN].quantile(0.25)), 2),
            "p75": round(float(df[TARGET_COLUMN].quantile(0.75)), 2),
            "p95": round(float(df[TARGET_COLUMN].quantile(0.95)), 2),
            "skewness_raw": round(float(df[TARGET_COLUMN].skew()), 3),
            "skewness_log1p": round(float(np.log1p(df[TARGET_COLUMN]).skew()), 3),
        },
        "working_vs_non_working_peaks": {
            "working_day_8am_avg": float(hourly_by_work.loc[8, "working_day"]),
            "working_day_5pm_avg": float(hourly_by_work.loc[17, "working_day"]),
            "working_day_6pm_avg": float(hourly_by_work.loc[18, "working_day"]),
            "non_working_day_1pm_avg": float(hourly_by_work.loc[13, "non_working_day"]),
        },
        "monthly_average_count": {int(k): float(v) for k, v in monthly_avg.items()},
        "yearly_average_count": {int(k): float(v) for k, v in yearly_avg.items()},
        "seasonal_average_count": season_avg,
        "pearson_correlations_with_count": {
            col: round(float(corr_matrix.loc[col, TARGET_COLUMN]), 4)
            for col in ["temp", "atemp", "humidity", "windspeed"]
        },
        "temp_atemp_correlation": round(float(corr_matrix.loc["temp", "atemp"]), 4),
        "weather_category_stats": weather_stats,
    }
    return summary


def generate_eda_charts(train_df: pd.DataFrame) -> list[str]:
    """Generate and save all Phase 2 EDA charts into reports/figures/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    df = train_df.copy()
    dt = pd.to_datetime(df[RAW_DATETIME_COLUMN])
    df["hour"] = dt.dt.hour
    df["month"] = dt.dt.month
    df["year"] = dt.dt.year
    df["weekday"] = dt.dt.dayofweek
    saved_paths: list[str] = []

    # 1. Target distribution (raw vs log1p)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(df[TARGET_COLUMN], bins=45, kde=True, color="#0ea5e9", ax=axes[0])
    mean_val = df[TARGET_COLUMN].mean()
    med_val = df[TARGET_COLUMN].median()
    p95_val = df[TARGET_COLUMN].quantile(0.95)
    axes[0].axvline(mean_val, color="#ef4444", linestyle="--", label=f"Mean: {mean_val:.1f}")
    axes[0].axvline(med_val, color="#10b981", linestyle="-.", label=f"Median: {med_val:.1f}")
    axes[0].axvline(p95_val, color="#8b5cf6", linestyle=":", label=f"95th pct: {p95_val:.1f}")
    axes[0].set_title("Hourly Rental Count Distribution (Right-Skewed)")
    axes[0].set_xlabel("Hourly Rentals (count)")
    axes[0].set_ylabel("Hours")
    axes[0].legend()

    log_target = np.log1p(df[TARGET_COLUMN])
    sns.histplot(log_target, bins=40, kde=True, color="#8b5cf6", ax=axes[1])
    axes[1].set_title("Log-Transformed Target: log(1 + count)")
    axes[1].set_xlabel("log1p(count)")
    axes[1].set_ylabel("Hours")

    fig.tight_layout()
    p1 = FIGURES_DIR / "01_target_distribution.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p1))

    # 2. Hourly pattern: working vs non-working day
    hourly_work = (
        df.groupby(["workingday", "hour"])[TARGET_COLUMN].mean().reset_index()
    )
    hourly_work["Day Type"] = hourly_work["workingday"].map(
        {1: "Working Day", 0: "Non-Working Day"}
    )
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    sns.lineplot(
        data=hourly_work,
        x="hour",
        y=TARGET_COLUMN,
        hue="Day Type",
        style="Day Type",
        markers=True,
        dashes=False,
        palette={"Working Day": "#0284c7", "Non-Working Day": "#f97316"},
        linewidth=2.3,
        ax=ax,
    )
    ax.set_xticks(range(0, 24))
    ax.set_title("Hourly Demand Pattern: Commute Peaks vs Afternoon Leisure")
    ax.set_xlabel("Hour of Day (0-23)")
    ax.set_ylabel("Average Rentals per Hour")
    fig.tight_layout()
    p2 = FIGURES_DIR / "02_hourly_working_vs_nonworking.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p2))

    # 3. Monthly pattern split by year (2011 vs 2012)
    monthly_yr = df.groupby(["month", "year"])[TARGET_COLUMN].mean().reset_index()
    monthly_yr["Year"] = monthly_yr["year"].astype(str)
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    sns.barplot(
        data=monthly_yr,
        x="month",
        y=TARGET_COLUMN,
        hue="Year",
        palette={"2011": "#64748b", "2012": "#06b6d4"},
        ax=ax,
    )
    ax.set_xticks(range(12))
    ax.set_xticklabels(month_names)
    ax.set_title("Monthly Average Hourly Demand by Year (2011 vs 2012 Growth)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average Rentals per Hour")
    fig.tight_layout()
    p3 = FIGURES_DIR / "03_monthly_seasonal_demand.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p3))

    # 4. Weather correlations and category averages
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    corr_features = ["temp", "atemp", "humidity", "windspeed"]
    corrs = [df[c].corr(df[TARGET_COLUMN]) for c in corr_features]
    corr_labels = ["Temperature (temp)", "Feels-Like Temp (atemp)", "Humidity", "Windspeed"]
    colors = ["#0ea5e9" if v >= 0 else "#8b5cf6" for v in corrs]
    axes[0].barh(corr_labels, corrs, color=colors)
    axes[0].axvline(0, color="#334155", linewidth=1)
    axes[0].set_xlim(-0.45, 0.50)
    axes[0].set_title("Pearson Correlation with Hourly Count")
    axes[0].set_xlabel("Correlation Coefficient")
    for idx, val in enumerate(corrs):
        offset = 0.015 if val >= 0 else -0.015
        ha = "left" if val >= 0 else "right"
        axes[0].text(val + offset, idx, f"{val:+.3f}", va="center", ha=ha, fontsize=9)

    w_stats = df.groupby("weather")[TARGET_COLUMN].agg(["mean", "count"]).reset_index()
    bars = axes[1].bar(
        w_stats["weather"].astype(str),
        w_stats["mean"],
        color=["#06b6d4", "#3b82f6", "#8b5cf6", "#f43f5e"][: len(w_stats)],
    )
    axes[1].set_title("Average Demand by Weather Code (with Sample Counts)")
    axes[1].set_xlabel("Weather Category (1=Clear, 2=Mist, 3=Light Precip, 4=Severe)")
    axes[1].set_ylabel("Average Rentals per Hour")
    axes[1].set_ylim(0, max(w_stats["mean"]) * 1.22)
    for bar, (_, row) in zip(bars, w_stats.iterrows()):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 5,
            f"{row['mean']:.1f}\n(n={int(row['count'])})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    fig.tight_layout()
    p4 = FIGURES_DIR / "04_weather_correlations_and_categories.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p4))

    # 5. Hour x Weekday heatmap
    pivot = df.pivot_table(
        index="weekday", columns="hour", values=TARGET_COLUMN, aggfunc="mean"
    )
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    pivot.index = [day_names[i] for i in pivot.index]

    fig, ax = plt.subplots(figsize=(13, 4.6))
    sns.heatmap(pivot, cmap="viridis", ax=ax, cbar_kws={"label": "Avg Rentals / Hour"})
    ax.set_title("Average Hourly Demand Heatmap (Day of Week vs Hour)")
    ax.set_xlabel("Hour of Day (0-23)")
    ax.set_ylabel("Day of Week")
    fig.tight_layout()
    p5 = FIGURES_DIR / "05_hour_weekday_heatmap.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p5))

    return saved_paths


def run_eda(train_df: pd.DataFrame, save_outputs: bool = True) -> dict[str, Any]:
    """Compute EDA statistics and generate figures."""
    summary = compute_eda_summary(train_df)
    if save_outputs:
        chart_paths = generate_eda_charts(train_df)
        summary["generated_charts"] = chart_paths
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        (REPORTS_DIR / "eda_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
    return summary
