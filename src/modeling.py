"""Phases 4-6: Baselines, 5-model validation benchmark, diagnostics, and final model artifact."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.config import (
    CATEGORICAL_FEATURES,
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    RAW_DATETIME_COLUMN,
    RAW_INPUT_COLUMNS,
    REPORTS_DIR,
    TARGET_COLUMN,
)
from src.data_audit import load_datasets
from src.features import CycleSenseFeatureEngineer, get_engineered_feature_names
from src.validation import (
    clip_predictions,
    compute_metrics,
    compute_segment_errors,
    make_chronological_split,
    make_competition_split,
)


def expm1_clip_nonneg(x: np.ndarray) -> np.ndarray:
    """Invert log1p predictions and clip negatives at zero."""
    return np.clip(np.expm1(x), 0.0, None)


def neg_rmsle_scorer(estimator, X: pd.DataFrame, y: pd.Series | np.ndarray) -> float:
    """Top-level picklable scorer returning negative RMSLE."""
    preds = estimator.predict(X)
    return -compute_metrics(y, preds)["rmsle"]


class GlobalMeanBaseline(BaseEstimator, RegressorMixin):
    """Simple baseline predicting the training mean rental count."""

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(shape=(len(X),), fill_value=self.mean_, dtype=float)


class TimeAwareBaseline(BaseEstimator, RegressorMixin):
    """Time-aware baseline predicting mean count by (hour, workingday) from training rows."""

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray):
        dt = pd.to_datetime(X[RAW_DATETIME_COLUMN], errors="raise")
        frame = pd.DataFrame(
            {
                "hour": dt.dt.hour.astype(int),
                "workingday": X["workingday"].astype(int),
                "y": np.asarray(y, dtype=float),
            }
        )
        self.global_mean_ = float(frame["y"].mean())
        self.hour_means_ = frame.groupby("hour")["y"].mean().to_dict()
        self.pair_means_ = frame.groupby(["hour", "workingday"])["y"].mean().to_dict()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        dt = pd.to_datetime(X[RAW_DATETIME_COLUMN], errors="raise")
        hours = dt.dt.hour.astype(int)
        works = X["workingday"].astype(int)
        preds = [
            self.pair_means_.get(
                (int(h), int(w)), self.hour_means_.get(int(h), self.global_mean_)
            )
            for h, w in zip(hours, works)
        ]
        return np.asarray(preds, dtype=float)


@dataclass(frozen=True)
class CandidateSpec:
    name: str
    family: str
    target_mode: str  # "raw" or "log1p"
    scale_numeric: bool
    estimator: BaseEstimator


def build_preprocessor(
    scale_numeric: bool, include_year: bool = True, drop_atemp: bool = False
) -> ColumnTransformer:
    """Create leakage-safe ColumnTransformer for engineered features."""
    all_features = get_engineered_feature_names(
        include_year=include_year, drop_atemp=drop_atemp
    )
    numeric_cols = [c for c in all_features if c not in CATEGORICAL_FEATURES]

    num_transformer: Any = StandardScaler() if scale_numeric else "passthrough"

    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("num", num_transformer, numeric_cols),
        ],
        remainder="drop",
    )


def build_candidate_pipeline(
    spec: CandidateSpec, include_year: bool = True, drop_atemp: bool = False
) -> Pipeline:
    """Build end-to-end Pipeline accepting raw pre-hour columns."""
    preprocessor = build_preprocessor(
        scale_numeric=spec.scale_numeric,
        include_year=include_year,
        drop_atemp=drop_atemp,
    )

    if spec.target_mode == "log1p":
        regressor: BaseEstimator = TransformedTargetRegressor(
            regressor=spec.estimator,
            func=np.log1p,
            inverse_func=expm1_clip_nonneg,
        )
    else:
        regressor = spec.estimator

    return Pipeline(
        steps=[
            (
                "features",
                CycleSenseFeatureEngineer(
                    include_year=include_year, drop_atemp=drop_atemp
                ),
            ),
            ("preprocess", preprocessor),
            ("model", regressor),
        ]
    )


def get_candidate_specs() -> list[CandidateSpec]:
    """Return the five candidate models across raw and log1p target modes."""
    specs: list[CandidateSpec] = []
    families = [
        ("Linear Regression", True, lambda: LinearRegression()),
        ("Ridge Regression", True, lambda: Ridge(alpha=10.0, random_state=RANDOM_STATE)),
        (
            "Decision Tree",
            False,
            lambda: DecisionTreeRegressor(
                max_depth=12, min_samples_leaf=5, random_state=RANDOM_STATE
            ),
        ),
        (
            "Random Forest",
            False,
            lambda: RandomForestRegressor(
                n_estimators=200,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        (
            "Gradient Boosting",
            False,
            lambda: GradientBoostingRegressor(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=5,
                min_samples_leaf=5,
                subsample=0.8,
                random_state=RANDOM_STATE,
            ),
        ),
    ]

    for target_mode in ("raw", "log1p"):
        label_suffix = " (Raw Target)" if target_mode == "raw" else " (Log Target)"
        for family_name, scale_num, factory in families:
            specs.append(
                CandidateSpec(
                    name=f"{family_name}{label_suffix}",
                    family=family_name,
                    target_mode=target_mode,
                    scale_numeric=scale_num,
                    estimator=factory(),
                )
            )
    return specs


def evaluate_models_on_split(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    split_name: str,
    include_year: bool = True,
    drop_atemp: bool = False,
) -> tuple[pd.DataFrame, dict[str, Pipeline | BaseEstimator], dict[str, np.ndarray]]:
    """Train baselines and all candidate pipelines on one split and collect metrics."""
    X_train = train_df[RAW_INPUT_COLUMNS].copy()
    y_train = train_df[TARGET_COLUMN].copy()
    X_val = val_df[RAW_INPUT_COLUMNS].copy()
    y_val = val_df[TARGET_COLUMN].copy()

    rows: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline | BaseEstimator] = {}
    val_predictions: dict[str, np.ndarray] = {}

    # Baselines
    baselines: list[tuple[str, str, BaseEstimator]] = [
        ("Baseline (Global Mean)", "Baseline", GlobalMeanBaseline()),
        ("Baseline (Hour x WorkingDay Mean)", "Baseline", TimeAwareBaseline()),
    ]
    for name, family, model in baselines:
        model.fit(X_train, y_train)
        pred_train = clip_predictions(model.predict(X_train))
        pred_val = clip_predictions(model.predict(X_val))
        m_train = compute_metrics(y_train, pred_train)
        m_val = compute_metrics(y_val, pred_val)
        rows.append(
            {
                "split": split_name,
                "model": name,
                "family": family,
                "target_mode": "raw",
                "train_rmsle": round(m_train["rmsle"], 4),
                "val_rmsle": round(m_val["rmsle"], 4),
                "val_mae": round(m_val["mae"], 2),
                "val_rmse": round(m_val["rmse"], 2),
                "raw_negative_preds": m_val["raw_negative_predictions"],
            }
        )
        fitted_models[name] = model
        val_predictions[name] = pred_val

    # Five candidate model families
    for spec in get_candidate_specs():
        pipe = build_candidate_pipeline(
            spec, include_year=include_year, drop_atemp=drop_atemp
        )
        pipe.fit(X_train, y_train)

        raw_pred_train = pipe.predict(X_train)
        raw_pred_val = pipe.predict(X_val)
        m_train = compute_metrics(y_train, raw_pred_train)
        m_val = compute_metrics(y_val, raw_pred_val)

        rows.append(
            {
                "split": split_name,
                "model": spec.name,
                "family": spec.family,
                "target_mode": spec.target_mode,
                "train_rmsle": round(m_train["rmsle"], 4),
                "val_rmsle": round(m_val["rmsle"], 4),
                "val_mae": round(m_val["mae"], 2),
                "val_rmse": round(m_val["rmse"], 2),
                "raw_negative_preds": m_val["raw_negative_predictions"],
            }
        )
        fitted_models[spec.name] = pipe
        val_predictions[spec.name] = clip_predictions(raw_pred_val)

    results_df = pd.DataFrame(rows).sort_values("val_rmsle").reset_index(drop=True)
    return results_df, fitted_models, val_predictions


def run_atemp_ablation(
    train_df: pd.DataFrame, val_df: pd.DataFrame
) -> pd.DataFrame:
    """Compare keeping vs dropping correlated atemp across the Log-Target models."""
    rows = []
    X_train = train_df[RAW_INPUT_COLUMNS].copy()
    y_train = train_df[TARGET_COLUMN].copy()
    X_val = val_df[RAW_INPUT_COLUMNS].copy()
    y_val = val_df[TARGET_COLUMN].copy()

    log_specs = [s for s in get_candidate_specs() if s.target_mode == "log1p"]
    for drop_atemp in (False, True):
        feat_label = "Without atemp" if drop_atemp else "With temp + atemp"
        for spec in log_specs:
            pipe = build_candidate_pipeline(spec, include_year=True, drop_atemp=drop_atemp)
            pipe.fit(X_train, y_train)
            m_val = compute_metrics(y_val, pipe.predict(X_val))
            rows.append(
                {
                    "feature_set": feat_label,
                    "family": spec.family,
                    "val_rmsle": round(m_val["rmsle"], 4),
                    "val_mae": round(m_val["mae"], 2),
                    "val_rmse": round(m_val["rmse"], 2),
                }
            )
    return pd.DataFrame(rows)


def generate_model_diagnostic_charts(
    comp_results: pd.DataFrame,
    val_df: pd.DataFrame,
    winner_name: str,
    winner_pipe: Pipeline,
    winner_preds: np.ndarray,
    segment_df: pd.DataFrame,
    importance_df: pd.DataFrame,
) -> list[str]:
    """Save Phase 5 model comparison, residual, segment, and feature importance charts."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved: list[str] = []

    # 6. Model comparison chart (RMSLE & MAE across baselines + 5 models)
    plot_df = comp_results.sort_values("val_rmsle", ascending=True).copy()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    palette = [
        "#10b981" if m == winner_name else ("#94a3b8" if "Baseline" in m else "#0ea5e9")
        for m in plot_df["model"]
    ]
    axes[0].barh(plot_df["model"], plot_df["val_rmsle"], color=palette)
    axes[0].invert_yaxis()
    axes[0].set_title("Validation RMSLE (Lower is Better)")
    axes[0].set_xlabel("RMSLE on Days 15-19 Validation")
    for idx, val in enumerate(plot_df["val_rmsle"]):
        axes[0].text(val + 0.015, idx, f"{val:.4f}", va="center", fontsize=8.5)
    axes[0].set_xlim(0, plot_df["val_rmsle"].max() * 1.16)

    axes[1].barh(plot_df["model"], plot_df["val_mae"], color=palette)
    axes[1].invert_yaxis()
    axes[1].set_title("Validation MAE (Rentals / Hour, Lower is Better)")
    axes[1].set_xlabel("MAE on Days 15-19 Validation")
    for idx, val in enumerate(plot_df["val_mae"]):
        axes[1].text(val + 2.0, idx, f"{val:.1f}", va="center", fontsize=8.5)
    axes[1].set_xlim(0, plot_df["val_mae"].max() * 1.16)

    fig.tight_layout()
    p6 = FIGURES_DIR / "06_model_comparison.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved.append(str(p6))

    # 7. Predicted vs Actual & Residual Diagnostics for Winning Model
    y_val = val_df[TARGET_COLUMN].to_numpy(dtype=float)
    residuals = y_val - winner_preds
    dt_val = pd.to_datetime(val_df[RAW_DATETIME_COLUMN])

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    axes[0].scatter(y_val, winner_preds, alpha=0.28, s=14, color="#0284c7")
    max_lim = max(y_val.max(), winner_preds.max()) * 1.05
    axes[0].plot([0, max_lim], [0, max_lim], color="#ef4444", linestyle="--", linewidth=1.5)
    axes[0].set_title(f"Predicted vs Actual ({winner_name})")
    axes[0].set_xlabel("Actual Rentals")
    axes[0].set_ylabel("Predicted Rentals")

    sns.histplot(residuals, bins=45, kde=True, color="#8b5cf6", ax=axes[1])
    axes[1].axvline(0, color="#ef4444", linestyle="--")
    axes[1].set_title("Residuals Distribution (Actual - Predicted)")
    axes[1].set_xlabel("Residual (Rentals)")

    hourly_cmp = pd.DataFrame(
        {"hour": dt_val.dt.hour, "Actual": y_val, "Predicted": winner_preds}
    ).groupby("hour").mean()
    axes[2].plot(hourly_cmp.index, hourly_cmp["Actual"], marker="o", label="Actual", color="#0f172a")
    axes[2].plot(hourly_cmp.index, hourly_cmp["Predicted"], marker="s", linestyle="--", label="Predicted", color="#06b6d4")
    axes[2].set_xticks(range(0, 24, 2))
    axes[2].set_title("Mean Hourly Profile on Validation")
    axes[2].set_xlabel("Hour of Day")
    axes[2].set_ylabel("Mean Rentals")
    axes[2].legend()

    fig.tight_layout()
    p7 = FIGURES_DIR / "07_predicted_vs_actual_and_residuals.png"
    fig.savefig(p7, dpi=150)
    plt.close(fig)
    saved.append(str(p7))

    # 8. Segment Errors & Top Feature Importances
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    seg_plot = segment_df[segment_df["segment_group"].isin(["demand_regime", "weather"])].copy()
    axes[0].barh(seg_plot["segment"], seg_plot["rmsle"], color="#0ea5e9")
    axes[0].invert_yaxis()
    axes[0].set_title(f"Segment Validation RMSLE ({winner_name})")
    axes[0].set_xlabel("RMSLE (Lower is Better)")
    for idx, (_, r) in enumerate(seg_plot.iterrows()):
        axes[0].text(
            r["rmsle"] + 0.01,
            idx,
            f"{r['rmsle']:.3f} (n={int(r['n_rows'])})",
            va="center",
            fontsize=8.5,
        )
    axes[0].set_xlim(0, seg_plot["rmsle"].max() * 1.28)

    top_imp = importance_df.head(12).copy()
    axes[1].barh(top_imp["feature"], top_imp["importance_mean"], xerr=top_imp["importance_std"], color="#8b5cf6")
    axes[1].invert_yaxis()
    axes[1].set_title("Top Input Features (Permutation Importance on Validation)")
    axes[1].set_xlabel("RMSLE / Score Impact When Permuted")

    fig.tight_layout()
    p8 = FIGURES_DIR / "08_segment_errors_and_feature_importance.png"
    fig.savefig(p8, dpi=150)
    plt.close(fig)
    saved.append(str(p8))

    return saved


def compute_validation_feature_importance(
    pipe: Pipeline, val_df: pd.DataFrame
) -> pd.DataFrame:
    """Compute permutation importance on raw pre-hour input columns on validation data."""
    X_val = val_df[RAW_INPUT_COLUMNS].copy()
    y_val = val_df[TARGET_COLUMN].copy()

    perm = permutation_importance(
        pipe,
        X_val,
        y_val,
        scoring=neg_rmsle_scorer,
        n_repeats=8,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    imp_df = pd.DataFrame(
        {
            "feature": RAW_INPUT_COLUMNS,
            "importance_mean": np.round(perm.importances_mean, 5),
            "importance_std": np.round(perm.importances_std, 5),
        }
    ).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    return imp_df


def run_phases_4_to_6() -> dict[str, Any]:
    """Execute validation setup, 5-model comparison, robustness checks, final fit, and artifacts."""
    train_df, test_df, sample_sub_df = load_datasets()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Phase 4A: Primary competition split (days 1-14 vs days 15-19)
    tr_idx, va_idx = make_competition_split(train_df, train_max_day=14)
    split_train = train_df.loc[tr_idx].copy()
    split_val = train_df.loc[va_idx].copy()

    comp_results, fitted_models, val_preds = evaluate_models_on_split(
        split_train,
        split_val,
        split_name="competition_days_1_14_vs_15_19",
        include_year=True,
        drop_atemp=False,
    )

    # Phase 4B: Secondary chronological robustness check (Jan 2011-Jun 2012 vs Jul-Dec 2012)
    ch_tr_idx, ch_va_idx = make_chronological_split(train_df, cutoff_datetime="2012-07-01")
    chrono_train = train_df.loc[ch_tr_idx].copy()
    chrono_val = train_df.loc[ch_va_idx].copy()

    chrono_results, _, _ = evaluate_models_on_split(
        chrono_train,
        chrono_val,
        split_name="chronological_before_vs_after_2012_07_01",
        include_year=True,
        drop_atemp=False,
    )

    # Feature redundancy check: temp + atemp vs dropping atemp
    ablation_df = run_atemp_ablation(split_train, split_val)

    # Select winning model from competition validation (excluding baselines)
    non_baseline = comp_results[comp_results["family"] != "Baseline"].copy()
    winner_row = non_baseline.sort_values(
        by=["val_rmsle", "val_mae", "val_rmse"], ascending=[True, True, True]
    ).iloc[0]
    winner_name = str(winner_row["model"])
    winner_spec = next(s for s in get_candidate_specs() if s.name == winner_name)
    winner_pipe = fitted_models[winner_name]
    winner_val_preds = val_preds[winner_name]

    # Segment diagnostics & feature importance on validation set
    segment_df = compute_segment_errors(
        split_val, split_val[TARGET_COLUMN], winner_val_preds
    )
    importance_df = compute_validation_feature_importance(winner_pipe, split_val)

    # Diagnostic charts
    diag_charts = generate_model_diagnostic_charts(
        comp_results=comp_results,
        val_df=split_val,
        winner_name=winner_name,
        winner_pipe=winner_pipe,
        winner_preds=winner_val_preds,
        segment_df=segment_df,
        importance_df=importance_df,
    )

    # Save tabular evaluation CSVs for reports & future dashboard (Model Intelligence)
    combined_results = pd.concat([comp_results, chrono_results], ignore_index=True)
    combined_results.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    ablation_df.to_csv(REPORTS_DIR / "atemp_ablation.csv", index=False)
    segment_df.to_csv(REPORTS_DIR / "winner_segment_errors.csv", index=False)
    importance_df.to_csv(REPORTS_DIR / "winner_feature_importance.csv", index=False)

    # Save validation predictions for dashboard diagnostic plots
    val_diag_df = split_val[[RAW_DATETIME_COLUMN, "workingday", "season", "weather", TARGET_COLUMN]].copy()
    val_diag_df["predicted"] = np.round(winner_val_preds, 2)
    val_diag_df["residual"] = np.round(val_diag_df[TARGET_COLUMN] - val_diag_df["predicted"], 2)
    val_diag_df.to_csv(REPORTS_DIR / "validation_predictions.csv", index=False)

    # Phase 6: Refit winning pipeline on ALL 10,886 labelled training rows
    final_pipeline = build_candidate_pipeline(
        winner_spec, include_year=True, drop_atemp=False
    )
    final_pipeline.fit(train_df[RAW_INPUT_COLUMNS], train_df[TARGET_COLUMN])

    model_path = MODELS_DIR / "cyclesense_pipeline.joblib"
    joblib.dump(final_pipeline, model_path)

    # Predict on test.csv and verify submission format
    raw_test_preds = final_pipeline.predict(test_df[RAW_INPUT_COLUMNS])
    clipped_test_preds = clip_predictions(raw_test_preds)

    submission_df = pd.DataFrame(
        {
            "datetime": test_df[RAW_DATETIME_COLUMN].dt.strftime("%Y-%m-%d %H:%M:%S"),
            "count": np.round(clipped_test_preds, 4),
        }
    )
    assert len(submission_df) == len(sample_sub_df), "Submission row count mismatch"
    assert list(submission_df.columns) == list(sample_sub_df.columns), "Column mismatch"
    assert (submission_df["datetime"] == sample_sub_df["datetime"]).all(), "Datetime alignment mismatch"
    assert not submission_df["count"].isna().any(), "NaNs in predictions"
    assert (submission_df["count"] >= 0).all(), "Negative values in predictions"

    sub_path = REPORTS_DIR / "submission.csv"
    submission_df.to_csv(sub_path, index=False)

    # Persist metadata JSON
    chrono_winner_row = chrono_results[chrono_results["model"] == winner_name].iloc[0]
    metadata = {
        "winner_model": winner_name,
        "winner_family": winner_spec.family,
        "winner_target_mode": winner_spec.target_mode,
        "raw_input_columns": RAW_INPUT_COLUMNS,
        "engineered_feature_columns": get_engineered_feature_names(
            include_year=True, drop_atemp=False
        ),
        "primary_split": {
            "name": "competition_days_1_14_vs_15_19",
            "train_rows": int(len(split_train)),
            "val_rows": int(len(split_val)),
            "winner_val_rmsle": float(winner_row["val_rmsle"]),
            "winner_val_mae": float(winner_row["val_mae"]),
            "winner_val_rmse": float(winner_row["val_rmse"]),
        },
        "chronological_split": {
            "name": "before_vs_after_2012_07_01",
            "train_rows": int(len(chrono_train)),
            "val_rows": int(len(chrono_val)),
            "winner_val_rmsle": float(chrono_winner_row["val_rmsle"]),
            "winner_val_mae": float(chrono_winner_row["val_mae"]),
            "winner_val_rmse": float(chrono_winner_row["val_rmse"]),
        },
        "final_training_rows": int(len(train_df)),
        "test_prediction_rows": int(len(submission_df)),
        "test_prediction_summary": {
            "min": round(float(submission_df["count"].min()), 2),
            "median": round(float(submission_df["count"].median()), 2),
            "mean": round(float(submission_df["count"].mean()), 2),
            "max": round(float(submission_df["count"].max()), 2),
        },
        "artifacts": {
            "model_joblib": str(model_path),
            "submission_csv": str(sub_path),
            "model_comparison_csv": str(REPORTS_DIR / "model_comparison.csv"),
            "diagnostic_charts": diag_charts,
        },
    }
    (MODELS_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


if __name__ == "__main__":
    out = run_phases_4_to_6()
    print(json.dumps(out, indent=2))
