# CycleSense — Urban Mobility Intelligence

An hourly city-wide bicycle-sharing demand forecasting system powered by machine learning and presented through a light, white-themed glassmorphism Streamlit dashboard.

Built on the Kaggle **Bike Sharing Demand** dataset (Capital Bikeshare, Washington, D.C., 2011–2012).

---

## Project Overview & Scope

CycleSense estimates expected total hourly bike rentals (`count`) using historical calendar patterns, cyclical time features, and pre-hour weather conditions.

* **In scope:** City-wide hourly rental forecasting (`count`), exploratory analysis, leakage-safe 5-model validation benchmark, saved `joblib` inference pipeline, and a 4-section interactive dashboard.
* **Out of scope:** Station-level demand or dock rebalancing (no station IDs exist in the dataset), live weather API fetching (Prediction Studio accepts user-entered what-if inputs), and campus-specific validation without retraining on local data.

---

## Verified Model Comparison Results

Evaluated strictly without target leakage (`casual`, `registered`, and `count` excluded from `X`; predictions clipped at `0` prior to metric calculation):

| Model | Primary Val RMSLE (Days 15–19) | Val MAE | Val RMSE | Chronological RMSLE (`>= 2012-07-01`) |
| --- | ---: | ---: | ---: | ---: |
| **Gradient Boosting (Log Target) — Selected** | **0.3060** | **28.15** | **46.32** | **0.3275** |
| Random Forest (Log Target) | 0.3235 | 29.71 | 50.85 | 0.3945 |
| Random Forest (Raw Target) | 0.3380 | 29.13 | 50.92 | 0.3470 |
| Decision Tree (Raw Target) | 0.4049 | 35.82 | 63.73 | 0.4197 |
| Decision Tree (Log Target) | 0.4076 | 38.37 | 64.98 | 0.4734 |
| Gradient Boosting (Raw Target) | 0.4868 | 28.35 | 46.64 | 0.4052 |
| Baseline (`Hour x WorkingDay Mean`) | 0.5738 | 70.84 | 106.98 | 0.5304 |
| Ridge Regression (Log Target) | 0.8137 | 90.51 | 141.40 | 0.8299 |
| Linear Regression (Log Target) | 0.8155 | 90.74 | 141.80 | 0.8318 |
| Baseline (Global Mean) | 1.5237 | 142.90 | 183.59 | 1.3598 |

---

## Repository Structure

```text
CycleSense/
├── .streamlit/
│   └── config.toml                 # Forced light theme configuration
├── app/
│   └── app.py                      # 4-section white glassmorphism Streamlit dashboard
├── data/
│   ├── train.csv                   # 10,886 labelled hours (days 1-19 of each month)
│   ├── test.csv                    # 6,493 unlabelled hours (days 20-month end)
│   └── sampleSubmission.csv        # Competition submission schema
├── models/
│   ├── cyclesense_pipeline.joblib  # Saved feature engineering + Gradient Boosting pipeline
│   └── model_metadata.json         # Verified metrics, schema, and summary metadata
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_model_training_and_evaluation.ipynb
│   └── CycleSense_Colab_Phases_1_to_6.ipynb
├── reports/
│   ├── figures/                    # 8 static EDA and model diagnostic charts
│   ├── data_audit.json
│   ├── eda_summary.json
│   ├── model_comparison.csv
│   ├── atemp_ablation.csv
│   ├── winner_segment_errors.csv
│   ├── winner_feature_importance.csv
│   ├── validation_predictions.csv
│   ├── submission.csv
│   ├── model_comparison_report.md
│   └── presentation_guide.md
├── src/
│   ├── config.py
│   ├── data_audit.py
│   ├── eda.py
│   ├── features.py
│   ├── validation.py
│   ├── modeling.py
│   └── run_all.py
├── tests/
│   └── test_pipeline.py
└── requirements.txt
```

---

## Setup & Running Locally (Linux / macOS / WSL / Standard Python)

```bash
python -m venv .venv
source .venv/bin/activate        # On Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Reproduce Phases 1–6 Pipeline & Tests

```bash
python -m src.run_all
pytest -v
```

### Launch the Interactive Dashboard

```bash
streamlit run app/app.py
```

### Deploying for Free on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Open [https://share.streamlit.io](https://share.streamlit.io) and connect your GitHub repository.
3. Set **Main file path** to `app/app.py` and click **Deploy**.

---

## Dashboard Sections

1. **Command Center:** Historical KPIs, date/working-day filters, hourly pattern overview, and active forecast readout.
2. **Demand Explorer:** Interactive Plotly visualizations for monthly/yearly growth, weather impacts, hour × weekday heatmaps, and temperature/humidity relationships.
3. **Prediction Studio:** User-controlled what-if estimator powered by `models/cyclesense_pipeline.joblib`, plus a 24-hour curve for the chosen date and weather inputs.
4. **Model Intelligence:** Primary and chronological validation comparison charts, scoreboard, predicted-vs-actual scatter, residuals, segment errors, feature importance, and `atemp` redundancy check.
