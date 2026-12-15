# CycleSense — Presentation Script & Q&A Guide

Use this guide when presenting Phases 1–6 of **CycleSense**. Everything is written in plain English so you can explain the entire machine learning workflow confidently without needing deep Python jargon.

---

## Slide-by-Slide What to Show & Say

### Slide 1 — Problem & Scope ("What are we solving?")
* **What to say:**
  > "Our project, **CycleSense**, predicts how many bicycles will be rented across a city in a given hour based on the date, time, and weather conditions. Knowing hourly demand helps bike-share operators plan fleet capacity before rush hours and avoid shortages or wasted resources."
* **Honest scope boundary (very important!):**
  > "This version uses two years of historical hourly data from Capital Bikeshare in Washington, D.C. (2011–2012). It predicts **total city-wide hourly rentals**, not individual stations or live weather feeds."

---

### Slide 2 — The Dataset & Leakage Rule ("What data do we use and what do we exclude?")
* **Key facts:**
  * `train.csv` has **10,886 hours** (days 1–19 of every month, 2011–2012) with known rental counts.
  * `test.csv` has **6,493 hours** (days 20 to month-end) with hidden labels—so we cannot score ourselves on `test.csv` directly.
  * Zero missing cells, zero duplicate rows, and 58 missing time slots that we left untouched instead of making up numbers.
* **What to say about Leakage (examiners LOVE this point!):**
  > "In the training data, total rentals (`count`) equals `casual + registered` riders. We strictly removed `casual` and `registered` from our inputs because you wouldn't know how many riders showed up *before* the hour begins. Including them would be cheating—called **target leakage**."

---

### Slide 3 — Exploratory Data Analysis ("What patterns did we discover?")
Show charts `01_target_distribution.png`, `02_hourly_working_vs_nonworking.png`, `03_monthly_seasonal_demand.png`, and `04_weather_correlations_and_categories.png`.
* **What to say:**
  1. **Skewed demand (`01_target_distribution.png`):** "Most hours see moderate rentals (median **145**), while peak hours jump up to **977**. That skewed shape matters for choosing our training target."
  2. **Workday vs. Weekend (`02_hourly_working_vs_nonworking.png`):** "On working days, demand spikes sharply at **8 AM** (~480 rentals) and **5–6 PM** (~529 rentals) for commuters. On weekends and holidays, demand curves smoothly in the afternoon around **1 PM** (~388 rentals)."
  3. **Year & Season (`03_monthly_seasonal_demand.png`):** "Rentals rise in warmer months (peaking around June–September) and jumped substantially from **2011** (~144/hr average) to **2012** (~239/hr average) as the bike-share program grew."
  4. **Weather (`04_weather_correlations_and_categories.png`):** "Warmer temperature increases rentals (`+0.39` correlation), high humidity reduces them (`-0.32`), and severe weather code `4` has only **1 record** in training—so we avoid drawing strong conclusions about it."

---

### Slide 4 — Feature Engineering ("How did we help the model read time?")
* **What to say:**
  > "A raw timestamp like `2012-06-15 08:00:00` is just text to an algorithm. We extracted `hour`, `weekday`, `month`, `year`, and an `is_weekend` flag. We also converted hour, weekday, and month into **sine and cosine pairs**—because on a clock, 11 PM (23) and midnight (0) are right next to each other, not 23 units apart."
* **Also mention:**
  > "We applied the exact same feature function inside a saved scikit-learn pipeline so training, validation, and future predictions always see the exact same columns in the exact same order."

---

### Slide 5 — Validation Strategy ("How did we test fairly?")
* **What to say:**
  > "Because Kaggle hides `test.csv` labels, we held out **days 15–19 of every month (2,860 hours)** for validation and trained only on **days 1–14 (8,026 hours)**—matching how the competition splits months.
  > On top of that, we ran a **second strict forward-in-time test**—training on the first 18 months (Jan 2011–Jun 2012) and testing on the last 6 months (Jul–Dec 2012)—to prove the model still works when predicting into the future."
* **Explain the 3 metrics in plain English:**
  * **RMSLE (`0.3060`):** Measures percentage/relative error (Kaggle's main metric; protects against small errors on quiet nights looking tiny while huge counts dominate).
  * **MAE (`28.15`):** On average, predictions are within **±28 bikes per hour**.
  * **RMSE (`46.32`):** Penalizes big misses more heavily.

---

### Slide 6 — Model Comparison & Winner Selection
Show `06_model_comparison.png`, `07_predicted_vs_actual_and_residuals.png`, and `08_segment_errors_and_feature_importance.png`.
* **What to say:**
  > "We didn't jump straight to a complex model—we compared two simple baselines and five regression algorithms: Linear Regression, Ridge Regression, Decision Tree, Random Forest, and Gradient Boosting.
  > **Finding 1 — Linear models failed to beat the time-aware baseline:** A simple `Hour x WorkingDay` average baseline scored **0.5738 RMSLE**, while Linear and Ridge Regression scored **0.81–1.12 RMSLE** (and raw linear models predicted negative rentals over 180 times!). Why? Because rush-hour demand goes up at 8 AM, down at noon, and back up at 5 PM—a straight-line formula can't bend like that.
  > **Finding 2 — Predicting on a log scale helped hugely:** Because rental counts are skewed and the competition grades on log error (RMSLE), training **Gradient Boosting on `log(1 + count)`** dropped validation RMSLE from **0.4868** down to **0.3060**, eliminated negative predictions completely, and achieved our lowest error across all three metrics (**RMSLE 0.3060, MAE 28.15, RMSE 46.32**).
  > **Finding 3 — Stability:** Gradient Boosting (Log Target) also came in #1 on our strict future-only check (**0.3275 RMSLE**)."

---

### Slide 7 — Error Analysis, Final Artifact & Limitations
* **What to say:**
  * **Where the model is strongest:** "During busy weekday commute peaks, relative error is very tight (**0.206 RMSLE**), and residuals are centered cleanly around zero (`07_predicted_vs_actual_and_residuals.png`)."
  * **Where the model is weakest:** "Light rain/snow (`Weather 3`) has higher error (**0.532 RMSLE**) because bad-weather hours are rarer and rider behavior is harder to predict."
  * **What drives predictions (`08_segment_errors_and_feature_importance.png`):** "Time features (`datetime`) and `workingday` are by far the biggest drivers, followed by `humidity`, `weather`, and temperature."
  * **Deliverable built so far:** "We retrained the winning pipeline on all **10,886** labelled hours, saved the complete preprocessing-and-model pipeline (`models/cyclesense_pipeline.joblib`), verified it loads cleanly in a fresh Python process, and generated predictions for all **6,493** test hours (`reports/submission.csv`)."

---

## Quick Q&A Cheat Sheet (If Asked Tough Questions)

1. **Q: Why did you remove `casual` and `registered`?**
   **A:** "Because `casual + registered = count`. In real life, before an hour starts, you don't know how many casual or registered riders will rent a bike—so leaving them in would leak the answer."
2. **Q: Why didn't Random Forest win?**
   **A:** "Random Forest came very close (`0.3235` RMSLE vs `0.3060`), and actually memorized the training data a bit more (`0.1554` train RMSLE vs `0.3235` validation). Gradient Boosting generalized better on both the monthly split and the future chronological split."
3. **Q: Why did you keep both `temp` and `atemp` when they have 0.985 correlation?**
   **A:** "We actually tested removing `atemp` in an ablation check! Dropping `atemp` slightly helped Linear/Ridge and Random Forest, while Gradient Boosting got `0.3060` RMSLE with both vs `0.3073` without `atemp`—virtually identical. Testing it gave us evidence instead of guessing."
4. **Q: What happens if a model predicts a negative number of bikes?**
   **A:** "You can't rent `-5` bikes, and `log` fails on negatives—so our pipeline clips any negative estimate at `0` before reporting counts or calculating RMSLE. Even better, our winning log-target model produced **zero** negative predictions on validation and test."
5. **Q: Can this predict demand for individual bike stations on our campus today?**
   **A:** "No—and it's important to be honest about that. The Kaggle dataset only has city-wide totals from Washington, D.C. in 2011–2012 without station IDs. To deploy locally, we would retrain the same pipeline structure on local/station data."
