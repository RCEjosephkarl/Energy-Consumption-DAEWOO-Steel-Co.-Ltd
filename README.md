# Steel Industry Energy Consumption Forecasting (DAEWOO Steel Co., Ltd.)

Short-term (15-minute-ahead) industrial electricity demand forecasting, exploratory data analysis, and explainable machine learning (`XGBoost`, `LightGBM`, and `SHAP`) built on one full year of 15-minute plant telemetry (`35,040` intervals across 2018).

---

## Executive Summary

Industrial electricity costs and grid-peak demand penalties are driven by abrupt transitions between idle base load and heavy production runs. Using [Steel_industry_data.csv](data/Steel_industry_data.csv) and a leakage-free forecasting pipeline in [steel_energy_consumption_eda_ml.ipynb](notebooks/steel_energy_consumption_eda_ml.ipynb):

- **Champion Model (`XGBoost (L1)`)**: Selected strictly on Validation **WMAPE** without test-set peeking, achieving **`14.43%` Test WMAPE** (**`2.88 kWh` MAE**, **`6.35 kWh` RMSE**, **`R² = 0.945`**) on December 2018—cutting total volume-weighted error by **24.3% vs. 15-minute persistence (`19.08%`)** and **39.2% vs. linear Ridge regression (`23.74%`)**.
- **Zero-Safe & Physically Valid Predictions**: Because **53.6%** of all intervals sit in an idle/base-load regime (`<= 5 kWh`), unconstrained linear regression (`Ridge`) produced **183 negative predictions** on the test set (down to `-27.34 kWh`). Pairing an **L1 (MAE-aligned) objective** with non-negative clamping (`>= 0.0 kWh`) eliminated negative forecasts completely (**0 raw negative predictions** for `XGBoost (L1)` across CV, Validation, and Test).
- **Explainable Drivers (`SHAP`)**: Across December 2018, immediate consumption momentum (`usage_lag_1`), lagged emissions proxy (`CO2_tCO2_lag1`), weekly/daily shift recurrence (`usage_lag_672`, `usage_lag_96`), and cyclical time-of-day (`tod_cos`, `tod_sin`) drive forecast behavior across idle, ramp-up, and peak-load regimes.

![Test Model Comparison](reports/figures/09_test_metric_comparison.png)
*Headline December 2018 held-out comparison: `XGBoost (L1)` leads across WMAPE (primary selection criterion), MAE, and RMSE.*

---

## Repository Structure

```text
.
├── data/
│   └── Steel_industry_data.csv               # Raw 15-minute plant telemetry (35,040 rows x 11 cols, 2018)
├── notebooks/
│   └── steel_energy_consumption_eda_ml.ipynb # Executed notebook: EDA, preprocessing, modeling, and SHAP
├── reports/
│   └── figures/                              # Exported report figures (20 PNG charts from notebook)
└── README.md
```

---

## Business Framing & Data Integrity

### 1. Forecasting Horizon & Leakage Prevention
- **Target**: `Usage_kWh(t)` at 15-minute resolution.
- **Horizon**: **15-minute-ahead (1-step)** operational load forecasting.
- **Strict Leakage Control**: Contemporaneous sensor readings recorded *at* time `t`—specifically `CO2(tCO2)` (`r = 0.99` with `Usage_kWh`), reactive power (`r = 0.90`), power factors, and `Load_Type(t)`—are unavailable prior to interval `t`. All model inputs are restricted to **known calendar schedules** (cyclical time-of-day, day-of-week, day-of-year, weekend flag) and **strictly lagged telemetry (`<= t - 1`)**.

### 2. Timestamp Continuity Fix (`00:00` End-of-Day Quirk)
- In the raw CSV, midnight (`00:00`, `NSM = 0`) is recorded at the *end* of each calendar day with that day's date string instead of the next day's date.
- Continuity checks showed `|U(00:00) - U(23:45)| = 1.25 kWh` vs. `4.15 kWh` against same-day `00:15`. Shifting `00:00` timestamps forward by `+1 day` restored a strictly monotonic, gap-free 15-minute timeline (`2018-01-01 00:15` → `2019-01-01 00:00`, `35,039` exact 15-minute intervals, 0 missing values, 0 duplicates).

### 3. Why **WMAPE** Is the Primary Selection Criterion
With over half of all intervals near idle load (`median = 4.57 kWh`, `min = 0.00 kWh`), standard MAPE breaks down or exaggerates tiny absolute errors. **WMAPE** measures total kWh error relative to total energy consumed:

$$\text{WMAPE (\%)} = \frac{\sum_{i=1}^{n} |y_i - \hat{y}_i|}{\sum_{i=1}^{n} |y_i|} \times 100$$

This aligns directly with operational energy budgeting and naturally motivates comparing **L1 (`MAE`)** vs. **L2 (`RMSE`)** objectives.

---

## Part 1 — Data-Wise EDA

| Aspect | Observed Finding | Operational Implication |
| :--- | :--- | :--- |
| **Load Skewness** | Mean `27.39 kWh`, Median `4.57 kWh`, Max `157.18 kWh`; **53.6%** of intervals `<= 5 kWh` | Plant operates in distinct **idle vs. active production** regimes; requires non-linear models & non-negativity guarantees. |
| **Load Tiers** | `Light_Load` avg `8.63 kWh` (`18,072` rows), `Medium_Load` `38.45 kWh` (`9,696`), `Maximum_Load` `59.27 kWh` (`7,272`) | Steep step-changes between shift states dominate forecast variance. |
| **Sensor Coupling** | `CO2(tCO2)` (`r = 0.99`) and `Lagging_Current_Reactive.Power_kVarh` (`r = 0.90`) track usage simultaneously | Strong contemporaneous signals must be lagged (`t - 1`) to avoid target leakage. |

![Usage Distribution](reports/figures/01_usage_distribution.png)
*Right-skewed, bimodal distribution of `Usage_kWh`: 53.6% of 15-minute intervals sit at idle/base load (`<= 5 kWh`), while active steel runs reach `157.18 kWh`.*

![Usage by Category](reports/figures/02_usage_by_category.png)
*Energy demand stratified by `Load_Type`, `WeekStatus`, and `Day_of_week`: weekday production shifts drive sharp separation over weekends.*

![Correlation Heatmap](reports/figures/03_correlation_heatmap.png)
*Pearson correlation matrix across numerical telemetry, highlighting contemporaneous coupling with `CO2(tCO2)` (`0.99`) and lagging reactive power (`0.90`).*

---

## Part 2 — Time-Series EDA

- **Macro & Seasonal Profile**: Winter months (Jan/Feb) exhibit higher average demand than spring/autumn, while the daily average series yields ADF `stat = -2.771` (`p = 0.0625`, stationary at the 10% level).
- **Shift-Driven Intraday & Weekly Rhythm**: Weekday demand ramps sharply at `07:30–08:00`, sustains morning (`09:00–12:00`) and afternoon (`13:00–17:00`) peaks with a midday lunch dip, and drops after `18:00–20:00`. Saturdays run lighter shifts and Sundays stay mostly at base load.
- **Autocorrelation Structure**: Strong short-lag persistence (`lags 1–4`) plus a clear 24-hour seasonal echo at `lag = 96` motivates combining short autoregressive lags, rolling windows, and `24h / 48h / 7d` seasonal lags.

![Daily and Monthly Trend](reports/figures/04_daily_monthly_trend.png)
*2018 daily and monthly mean `Usage_kWh` trajectory with a 14-day centered rolling average.*

![Intraday Profile and Weekly Heatmap](reports/figures/05_intraday_heatmap.png)
*Weekday vs. weekend 15-minute load profile (left) and Day-of-Week × Hour demand heatmap (right).*

![Two Week 15-Minute Trajectory](reports/figures/06_two_week_15min_series.png)
*Raw 15-minute consumption across two weeks (`Jan 8 – Jan 21, 2018`), illustrating weekday shift ramps and Sunday base-load troughs.*

![ACF and PACF](reports/figures/07_acf_pacf.png)
*Autocorrelation (up to 24h / 96 lags) and Partial Autocorrelation (up to 12h / 48 lags), confirming immediate inertia and 24-hour periodicity.*

![Seasonal Decomposition](reports/figures/08_seasonal_decomposition.png)
*Additive daily seasonal decomposition (`period = 96` steps) over a 3-week slice, separating trend, repeating diurnal shift cycle, and residuals.*

---

## Model Comparison & Selection Results

Models were evaluated chronologically (**Train**: Jan–Sep 2018 [`25,535` rows] · **Validation**: Oct–Nov 2018 [`5,856` rows] · **Held-Out Test**: Dec 2018 [`2,977` rows]) plus 5-fold expanding-window `TimeSeriesSplit` CV on Jan–Nov 2018. All final predictions apply non-negative clamping (`>= 0.0 kWh`).

### Held-Out Test Set (December 2018) — Sorted by Primary Criterion (`WMAPE_%`)

| Model | Test WMAPE (%) | MAE (kWh) | RMSE (kWh) | R² | Raw Neg Count | Min Raw Pred (kWh) | Fit Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`XGBoost (L1)`** *(Val-Selected Champion)* | **14.43%** | **2.88** | **6.35** | **0.945** | 0 | 3.10 | 2.25 |
| `LightGBM (L2)` | 15.04% | 3.00 | 6.50 | 0.942 | 0 | 3.09 | 0.54 |
| `LightGBM (L1)` *(Best Val LightGBM)* | 15.61% | 3.12 | 6.71 | 0.938 | 0 | 3.05 | 1.94 |
| `XGBoost (L2)` | 15.91% | 3.18 | 6.74 | 0.938 | 0 | 3.12 | 0.70 |
| `Naive (t-1)` | 19.08% | 3.81 | 9.61 | 0.873 | 0 | 2.88 | — |
| `Ridge` *(Linear Baseline)* | 23.74% | 4.74 | 8.42 | 0.903 | **183** | **-27.34** | 0.02 |
| `Seasonal Naive (24h)` | 60.33% | 12.05 | 23.79 | 0.224 | 0 | 2.88 | — |

- **5-Fold `TimeSeriesSplit` CV (`Jan–Nov 2018`)**: `XGBoost (L1)` led with `17.80% ± 2.03%` CV WMAPE (`0` raw negatives), followed by `LightGBM (L1)` at `17.83% ± 1.79%` (`0` raw negatives), `LightGBM (L2)` at `19.50%` (`4` raw negatives), `XGBoost (L2)` at `20.21%` (`8` raw negatives), and `Ridge` at `27.05%` (`785` raw negatives).
- **Validation Selection (`Oct–Nov 2018`)**: `XGBoost (L1)` ranked #1 (`16.02%` WMAPE, `0` raw negatives), followed by `LightGBM (L1)` (`16.31%` WMAPE, `1` raw negative of `-1.00 kWh` before clamping).

![One Week Test Forecast Overlay](reports/figures/10_test_forecast_overlay.png)
*December 3 – December 9, 2018 test forecast overlay comparing the Validation-WMAPE-selected `XGBoost (L1)` and `LightGBM (L1)` against actual demand.*

![Residual Diagnostics](reports/figures/11_residual_diagnostics.png)
*Test residual distribution (left) and Mean Absolute Error by hour of day (right): errors peak during active daytime shift transitions (`08:00–17:00`) and remain tightly near zero overnight.*

![Tree Feature Importance](reports/figures/12_tree_feature_importance.png)
*Traditional tree importance comparison: `XGBoost (L1)` gain share vs. `LightGBM (L1)` split share.*

---

## Model Interpretability (`SHAP` Global & Local)

Using exact `shap.TreeExplainer` values across all `2,977` December 2018 test observations (`XGBoost (L1)` baseline `E[f(X)] = 20.09 kWh`, `LightGBM (L1)` baseline `E[f(X)] = 27.35 kWh`):

### Global Interpretability
Both models agree closely on the top drivers by Mean `|SHAP|` impact (`XGBoost (L1)` / `LightGBM (L1)`):
1. **`usage_lag_1`** (prior 15-min load): **`16.72 kWh`** / **`18.19 kWh`**
2. **`CO2_tCO2_lag1`** (prior emissions proxy): **`2.82 kWh`** / **`2.69 kWh`**
3. **`tod_cos`** (cyclical time-of-day): **`1.30 kWh`** / **`1.21 kWh`**
4. **`usage_lag_672`** (1-week prior load): **`1.27 kWh`** / **`1.64 kWh`**
5. **`usage_lag_96`** (24-hour prior load): **`1.08 kWh`** / **`1.23 kWh`**

![Global SHAP Bar Comparison](reports/figures/13_shap_global_bar_comparison.png)
*Global Mean `|SHAP|` feature ranking comparing `LightGBM (L1)` and `XGBoost (L1)` on the December 2018 test set.*

![LightGBM Beeswarm Summary](reports/figures/14_shap_beeswarm_lgb.png)
*`LightGBM (L1)` global SHAP beeswarm: high prior consumption (red) drives strong positive load predictions, while idle prior readings (blue) pull predictions downward.*

![XGBoost Beeswarm Summary](reports/figures/15_shap_beeswarm_xgb.png)
*`XGBoost (L1)` global SHAP beeswarm showing consistent directional behavior across lag, emissions, and cyclical calendar features.*

![SHAP Dependence Plots](reports/figures/16_shap_dependence.png)
*`XGBoost (L1)` SHAP dependence plots for `usage_lag_1` (left) and `tod_sin` (right), illustrating the non-linear jump out of idle load and intraday shift modulation.*

### Local Interpretability (Operational Scenarios)
Inspecting three contrasting December 2018 intervals explains how the champion `XGBoost (L1)` model moves from its `20.09 kWh` baseline to individual predictions:

| Scenario | Timestamp | Actual (kWh) | `XGBoost (L1)` Pred | `LightGBM (L1)` Pred | `usage_lag_1` (kWh) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Peak Load** | `2018-12-19 14:15` | `149.18` | `109.20` | `107.13` | `98.03` |
| **Weekday Morning Ramp-Up** | `2018-12-03 08:30` | `56.84` | `65.82` | `64.58` | `34.99` |
| **Sunday Idle / Base Load** | `2018-12-16 06:00` | `3.53` | `4.13` | `4.17` | `4.07` |

![SHAP Waterfall Peak Load](reports/figures/17_shap_waterfall_peak.png)
*Peak Load (`2018-12-19 14:15`): high `usage_lag_1` (`+51.35 kWh`), `CO2_tCO2_lag1` (`+10.1 kWh`), and `usage_lag_3` (`116.46 kWh`) push the forecast up to `109.20 kWh`.*

![SHAP Waterfall Morning Ramp-Up](reports/figures/18_shap_waterfall_ramp.png)
*Weekday Morning Ramp-Up (`2018-12-03 08:30`): rising momentum (`usage_lag_1 = 34.99`, `usage_diff_1 = 29.41`, `+9.51 kWh`) combined with morning `tod_cos` (`+1.56 kWh`) and `CO2_tCO2_lag1` (`+3.44 kWh`) drives the startup forecast (`65.82 kWh`).*

![SHAP Waterfall Sunday Idle](reports/figures/19_shap_waterfall_idle.png)
*Sunday Idle / Base Load (`2018-12-16 06:00`): low `usage_lag_1` (`4.07`, `-12.43 kWh`), zero `CO2_tCO2_lag1` (`-2.34 kWh`), and weekly/daily idle anchors (`-0.97` / `-0.79 kWh`) pull the prediction cleanly down to `4.13 kWh`.*

![Local SHAP Peak Comparison](reports/figures/20_shap_local_peak_comparison.png)
*Side-by-side local attribution comparison at Peak Load (`2018-12-19 14:15`) between `LightGBM (L1)` and `XGBoost (L1)`.*

---

## Limitations & Next Steps

1. **Sudden Peak Damping**: As seen in the Peak Load local SHAP case (`149.18 kWh` actual vs. `109.20 kWh` predicted), lag-driven tree models smooth abrupt furnace/mill spikes when `t-1` has not yet peaked. Integrating **planned production/shift schedules** or **quantile loss** (`P90` peak risk bands) would improve peak-demand alerts.
2. **Horizon Scope**: Results reflect **15-minute-ahead** forecasting (`t-1` lags available). Day-ahead (`24h`) scheduling requires retraining without lags `< 96` steps.
3. **Single-Year Dataset**: Data spans 2018 only; multi-year data would strengthen holiday and annual seasonality generalization.

---

## Reproducibility

The project runs on the pre-configured `.venv` environment (`pandas 3.0.6`, `numpy 2.0.0`, `scikit-learn 1.9.1`, `xgboost 3.4.1`, `lightgbm 4.7.0`, `shap 0.54.1`, `statsmodels 0.15.0`).

```bash
# Execute the full notebook end-to-end
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/steel_energy_consumption_eda_ml.ipynb

# Or open interactively in JupyterLab
.venv/bin/jupyter lab notebooks/steel_energy_consumption_eda_ml.ipynb
```

---

## Dataset Citation

S. V E, C. Shin, and Y. Cho. "Steel Industry Energy Consumption," UCI Machine Learning Repository, 2021. [Online]. Available: https://doi.org/10.24432/C52G8C.
