# CycleSense — Model Comparison & Validation Report (Phases 1–6)

All findings, metrics, and artifacts below were reproduced from the supplied Kaggle Bike Sharing Demand files (`data/train.csv`, `data/test.csv`, `data/sampleSubmission.csv`) via Google Colab execution of `CycleSense_Colab_Phases_1_to_6.ipynb`.

---

## 1. Data Audit & Leakage Discipline

| Audit Check | Observed Value | Interpretation |
| --- | --- | --- |
| Training rows / columns | 10,886 / 12 | Days 1–19 of each month (`2011-01-01 00:00:00` to `2012-12-19 23:00:00`) |
| Test rows / columns | 6,493 / 9 | Days 20 to month-end (`2011-01-20 00:00:00` to `2012-12-31 23:00:00`); labels hidden |
| Empty cells (`train` / `test`) | 0 / 0 | No cell-level imputation required |
| Duplicate rows / timestamps | 0 / 0 | Clean unique hourly timestamps |
| Missing hourly slots (`train` days 1–19) | 58 | Unrecorded time slots; preserved without fabricating targets |
| `casual + registered == count` mismatches | 0 | Verified exact target identity |
| Weather category 4 (`Heavy Rain/Snow/Fog`) | 1 row in `train`, 2 rows in `test` | Rare category; handled safely via `OneHotEncoder(handle_unknown="ignore")` |

**Non-negotiable leakage rule:** `casual`, `registered`, and `count` are strictly excluded from predictor matrix `X` (enforced at runtime in `src/features.py`), and raw `datetime` text is replaced by deterministic engineered features before fitting.

---

## 2. Exploratory Data Analysis Highlights

* **Target distribution (`count`):** Mean `191.57`, median `145.0`, std `181.14`, min `1`, max `977`, 95th percentile `563.75`, skewness `1.242`. Applying `log1p(count)` reduces extreme right-skew and aligns regression error with the competition metric (RMSLE).
* **Working vs. non-working hourly rhythm:** Working days show strong commute peaks at 8 AM (`479.95` avg rentals), 5 PM (`529.21`), and 6 PM (`495.49`). Non-working days show a broad afternoon leisure peak around 1 PM (`387.82`).
* **Seasonal & yearly shift:** Monthly mean demand rises from January (`90.37`) to June (`242.03`), stays strong through October (`227.70`), and declines in late autumn/winter. Overall average hourly demand grew from `144.22` in 2011 to `238.56` in 2012.
* **Weather correlations with `count`:** `temp` (`+0.3945`), `atemp` (`+0.3898`), `humidity` (`-0.3174`), `windspeed` (`+0.1014`). Note that `temp` and `atemp` have Pearson correlation `0.9849`.

Charts saved in `reports/figures/`:
* `01_target_distribution.png`
* `02_hourly_working_vs_nonworking.png`
* `03_monthly_seasonal_demand.png`
* `04_weather_correlations_and_categories.png`
* `05_hour_weekday_heatmap.png`

---

## 3. Feature Engineering & Validation Setup

All candidate pipelines apply the identical deterministic feature transformer (`CycleSenseFeatureEngineer`) producing 19 predictors from the 9 pre-hour input columns:
* Calendar & weather predictors: `season`, `holiday`, `workingday`, `weather`, `temp`, `atemp`, `humidity`, `windspeed`
* Extracted time features: `hour`, `weekday`, `month`, `year`, `is_weekend`
* Cyclical encodings: `hour_sin`, `hour_cos`, `weekday_sin`, `weekday_cos`, `month_sin`, `month_cos`

Categorical fields (`season`, `weather`) are one-hot encoded (`OneHotEncoder(handle_unknown="ignore")`). Numeric inputs are standardized (`StandardScaler`) for Linear and Ridge Regression and passed directly for tree-based models. All preprocessors are fit strictly on training folds.

Two validation splits were evaluated:
1. **Primary competition-matched split:** Days 1–14 of each month (`8,026` rows) for training, Days 15–19 (`2,860` rows) for validation.
2. **Secondary chronological robustness check:** Continuous forward-in-time split before vs. from `2012-07-01` (`8,151` train rows / `2,735` validation rows).

Predictions below zero are clipped at `0.0` prior to computing RMSLE, MAE, and RMSE.

---

## 4. Model Comparison Results

### A. Primary Validation Split (Days 1–14 Train / Days 15–19 Validation)

| Model | Target Mode | Train RMSLE | Val RMSLE | Val MAE | Val RMSE | Raw Negative Preds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Gradient Boosting (Log Target)** | `log1p` | **0.2215** | **0.3060** | **28.15** | **46.32** | **0** |
| Random Forest (Log Target) | `log1p` | 0.1554 | 0.3235 | 29.71 | 50.85 | 0 |
| Random Forest (Raw Target) | `raw` | 0.1911 | 0.3380 | 29.13 | 50.92 | 0 |
| Decision Tree (Raw Target) | `raw` | 0.2618 | 0.4049 | 35.82 | 63.73 | 0 |
| Decision Tree (Log Target) | `log1p` | 0.2637 | 0.4076 | 38.37 | 64.98 | 0 |
| Gradient Boosting (Raw Target) | `raw` | 0.4104 | 0.4868 | 28.35 | 46.64 | 66 |
| Baseline (`Hour x WorkingDay Mean`) | `raw` | 0.6369 | 0.5738 | 70.84 | 106.98 | 0 |
| Ridge Regression (Log Target) | `log1p` | 0.8121 | 0.8137 | 90.51 | 141.40 | 0 |
| Linear Regression (Log Target) | `log1p` | 0.8121 | 0.8155 | 90.74 | 141.80 | 0 |
| Ridge Regression (Raw Target) | `raw` | 1.1240 | 1.1197 | 90.13 | 127.74 | 181 |
| Linear Regression (Raw Target) | `raw` | 1.1251 | 1.1239 | 90.31 | 128.01 | 183 |
| Baseline (Global Mean) | `raw` | 1.5797 | 1.5237 | 142.90 | 183.59 | 0 |

### B. Chronological Robustness Check (Before vs. After `2012-07-01`)

| Model | Val RMSLE | Val MAE | Val RMSE |
| --- | ---: | ---: | ---: |
| **Gradient Boosting (Log Target)** | **0.3275** | **47.15** | **73.32** |
| Random Forest (Raw Target) | 0.3470 | 53.55 | 82.75 |
| Random Forest (Log Target) | 0.3945 | 61.36 | 94.30 |
| Gradient Boosting (Raw Target) | 0.4052 | 47.92 | 71.54 |
| Decision Tree (Raw Target) | 0.4197 | 58.82 | 92.19 |
| Decision Tree (Log Target) | 0.4734 | 65.65 | 104.59 |
| Baseline (`Hour x WorkingDay Mean`) | 0.5304 | 102.17 | 144.43 |
| Ridge Regression (Log Target) | 0.8299 | 134.58 | 197.37 |
| Linear Regression (Log Target) | 0.8318 | 135.24 | 198.15 |
| Baseline (Global Mean) | 1.3598 | 178.28 | 235.98 |

### C. Correlated `temp` vs. `atemp` Ablation (`Log Target` Models)

| Model Family | With `temp + atemp` (RMSLE / MAE) | Without `atemp` (RMSLE / MAE) |
| --- | --- | --- |
| Linear Regression | 0.8155 / 90.74 | 0.8106 / 90.20 |
| Ridge Regression | 0.8137 / 90.51 | 0.8105 / 90.14 |
| Decision Tree | 0.4076 / 38.37 | 0.4119 / 37.69 |
| Random Forest | 0.3235 / 29.71 | 0.3213 / 29.19 |
| Gradient Boosting | **0.3060** / 28.15 | 0.3073 / **27.62** |

---

## 5. Model Selection Rationale & Diagnostics

**Selected Model:** **`Gradient Boosting (Log Target)`**

1. **Best across all three primary metrics:** Achieves the lowest validation RMSLE (`0.3060`), lowest MAE (`28.15`), and lowest RMSE (`46.32`), beating the `Hour x WorkingDay` baseline (`0.5738` RMSLE, `70.84` MAE) by ~47% on RMSLE and ~60% on MAE.
2. **Why `log1p` target transformation helped:** Comparing `Gradient Boosting (Raw Target)` (`0.4868` RMSLE, `66` negative predictions) with `Gradient Boosting (Log Target)` (`0.3060` RMSLE, `0` negative predictions) shows that training on `log1p(count)` aligns squared-error optimization with relative/log-scale errors and avoids negative count predictions.
3. **Strongest forward-in-time stability:** Remains #1 in the chronological holdout (`Jul–Dec 2012` RMSLE `0.3275`, MAE `47.15`). Note that MAE increases in late 2012 because 2012 ridership volume is substantially higher than 2011, while relative error (RMSLE) remains stable.
4. **Controlled train-vs-validation gap:** `0.2215` train RMSLE vs. `0.3060` validation RMSLE shows much tighter generalization than `Random Forest (Log Target)` (`0.1554` train vs. `0.3235` validation).
5. **Segment error analysis (`winner_segment_errors.csv`):**
   * **Working Day vs. Non-Working Day:** `0.2854` vs. `0.3433` RMSLE.
   * **Commute Peak (Work 7–9 AM, 5–7 PM):** `0.2057` RMSLE (`MAE 49.73` on mean `408.86`).
   * **Overnight Low (0–5 AM):** `0.3977` RMSLE (`MAE 6.07` on mean `26.07`).
   * **Light Rain/Snow (`Weather 3`):** `0.5321` RMSLE (`MAE 46.38`, `n=208`) — higher relative error during adverse weather.

Diagnostic charts saved in `reports/figures/`:
* `06_model_comparison.png`
* `07_predicted_vs_actual_and_residuals.png`
* `08_segment_errors_and_feature_importance.png`

---

## 6. Final Refit & Production Artifacts

* Refitted `Gradient Boosting (Log Target)` on all `10,886` rows of `train.csv`.
* Saved complete preprocessing + feature engineering + model pipeline to `models/cyclesense_pipeline.joblib` (`1,328,364` bytes) and metadata to `models/model_metadata.json`.
* Generated `reports/submission.csv` across all `6,493` test hours (`min: 0.8903`, `median: 145.27`, `mean: 185.37`, `max: 921.32`).

---

## 7. Known Limitations

* **Historical scope (2011–2012 Washington, D.C.):** Represents a historical city case study; not calibrated to current local or campus ridership without retraining.
* **City-wide aggregate only:** Predicts total hourly rentals (`count`); does not forecast station-level dock availability or rebalancing routes.
* **Manual weather inputs:** Predictions assume weather inputs (`temp`, `humidity`, `windspeed`, `weather`) are provided; live weather API integration is future work.
* **Rare severe weather (`weather == 4`):** Only 1 training record exists, so estimates under severe weather cannot be reliably validated.
