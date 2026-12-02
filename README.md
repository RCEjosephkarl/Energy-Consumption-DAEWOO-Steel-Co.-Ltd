# Steel Industry Energy Consumption Forecasting (DAEWOO Steel Co., Ltd.)

Short-term (15-minute-ahead) industrial electricity demand forecasting, exploratory data analysis, and explainable machine learning (`XGBoost`, `LightGBM`, and `SHAP`) built on one full year of 15-minute plant telemetry (`35,040` intervals across 2018).

---

## Executive Summary

Industrial electricity bills and grid-peak penalties are driven by sudden shifts between idle base load and heavy production runs. Using [Steel_industry_data.csv](data/Steel_industry_data.csv) and a leakage-free forecasting pipeline in [steel_energy_consumption_eda_ml.ipynb](notebooks/steel_energy_consumption_eda_ml.ipynb):

- **Champion Model**: **`XGBoost (L1)`** (selected strictly on Validation **WMAPE** without test-set peeking) achieved **`14.43%` Test WMAPE** (**`2.88 kWh` MAE**, **`6.35 kWh` RMSE**, **`R² = 0.945`**) on the held-out December 2018 test month—reducing total volume-weighted error by **24.3% relative to a 15-minute persistence baseline** (`19.08%` WMAPE) and **39.2% relative to linear Ridge regression** (`23.74%` WMAPE).
- **Zero-Safe & Physically Valid Predictions**: Because **53.6%** of all plant intervals sit in an idle/base-load regime (`<= 5 kWh`), unconstrained linear regression (`Ridge`) produced **183 negative predictions** on the test set (down to `-27.34 kWh`). Pairing an **L1 (MAE-aligned) objective** with non-negative clamping (`>= 0.0 kWh`) eliminated negative forecasts completely (**0 raw negative predictions** for `XGBoost (L1)` across CV, Validation, and Test).
- **Explainable Drivers (`SHAP`)**: Across December 2018, short-term momentum (`usage_lag_1`), lagged emissions proxy (`CO2_tCO2_lag1`), weekly/daily shift recurrence (`usage_lag_672`, `usage_lag_96`), and cyclical time-of-day (`tod_cos`, `tod_sin`) account for the majority of forecast adjustments.

---

## Repository Structure

```text
.
├── data/
│   └── Steel_industry_data.csv               # Raw 15-minute plant telemetry (35,040 rows x 11 cols, 2018)
├── notebooks/
│   └── steel_energy_consumption_eda_ml.ipynb # End-to-end EDA, preprocessing, modeling, and SHAP analysis
└── README.md
```

---

## Business Framing & Methodology

### 1. Forecasting Horizon & Leakage Prevention
- **Target**: `Usage_kWh(t)` at 15-minute resolution.
- **Horizon**: **15-minute-ahead (1-step)** operational load forecasting.
- **Strict Leakage Control**: Contemporaneous sensor readings recorded *at* time `t`—specifically `CO2(tCO2)` (`r = 0.99` with `Usage_kWh`), reactive power (`r = 0.90`), power factors, and `Load_Type(t)`—are unavailable prior to interval `t`. All model inputs are restricted to **known calendar schedules** (cyclical time-of-day, day-of-week, day-of-year, weekend indicator) and **strictly lagged telemetry (`<= t - 1`)**.

### 2. Data Quality Fix (`00:00` End-of-Day Timestamp Quirk)
- In the raw CSV, midnight (`00:00`, `NSM = 0`) is stored at the *end* of each calendar day with that day's date string instead of the next day's date.
- Continuity verification confirmed `00:00` belongs immediately after `23:45` (`|U(00:00) - U(23:45)| = 1.25 kWh` vs. `4.15 kWh` against same-day `00:15`). Shifting `00:00` timestamps forward by `+1 day` restored a strictly monotonic, gap-free 15-minute timeline (`2018-01-01 00:15` to `2019-01-01 00:00`, `35,039` exact 15-minute steps, zero missing values, zero duplicates).

### 3. Why **WMAPE** Is the Primary Selection Criterion
With over half of all intervals near idle load (`median = 4.57 kWh`, `min = 0.00 kWh`), standard MAPE breaks down or over-weights low-wattage intervals. **WMAPE** (Weighted Mean Absolute Percentage Error) measures total kWh error relative to total energy consumed:

$$\text{WMAPE (\%)} = \frac{\sum_{i=1}^{n} |y_i - \hat{y}_i|}{\sum_{i=1}^{n} |y_i|} \times 100$$

This aligns directly with operational energy budgeting and naturally motivates comparing **L1 (`MAE`)** vs. **L2 (`RMSE`)** training objectives.

---

## Key Exploratory Findings (EDA)

| Aspect | Observed Finding | Operational Implication |
| :--- | :--- | :--- |
| **Load Skewness** | Mean `27.39 kWh`, Median `4.57 kWh`, Max `157.18 kWh`; **53.6%** of intervals `<= 5 kWh` | Plant operates in distinct **idle vs. active production** regimes; requires non-linear models & non-negativity guarantees. |
| **Load Tiers** | `Light_Load` avg `8.63 kWh` (`18,072` rows), `Medium_Load` `38.45 kWh` (`9,696`), `Maximum_Load` `59.27 kWh` (`7,272`) | Steep step-changes between shift states dominate forecast variance. |
| **Intraday & Weekly Cycles** | Weekday load ramps around `07:30–08:00`, peaks morning (`09:00–12:00`) & afternoon (`13:00–17:00`) with a midday dip; Sundays remain near base load | Strong 24h (`lag = 96`) and 7-day (`lag = 672`) seasonality anchor forecasts. |
| **Temporal Structure** | Daily mean ADF `stat = -2.771` (`p = 0.0625`, stationary at 10% level); strong ACF through short lags and `lag = 96` | Combining short autoregressive lags (`15m–2h`), rolling windows (`1h–24h`), and seasonal lags captures both inertia and shift schedules. |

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

- **5-Fold `TimeSeriesSplit` CV (`Jan–Nov 2018`)**: `XGBoost (L1)` led with `17.80% ± 2.03%` CV WMAPE (`0` raw negatives), followed closely by `LightGBM (L1)` at `17.83% ± 1.79%` (`0` raw negatives), while `Ridge` averaged `27.05%` with `785` raw negative predictions across folds.
- **Validation Selection (`Oct–Nov 2018`)**: `XGBoost (L1)` ranked #1 (`16.02%` WMAPE, `0` raw negatives), followed by `LightGBM (L1)` (`16.31%` WMAPE, `1` raw negative of `-1.00 kWh` before clamping).

---

## Model Interpretability (`SHAP`)

Using exact `shap.TreeExplainer` values across all `2,977` December 2018 test observations:

- **Global Feature Impact (Mean `|SHAP|` for Champion `XGBoost (L1)` / `LightGBM (L1)`)**:
  1. `usage_lag_1` (prior 15-min load): **`16.72 kWh`** / **`18.19 kWh`**
  2. `CO2_tCO2_lag1` (prior emissions proxy): **`2.82 kWh`** / **`2.69 kWh`**
  3. `tod_cos` (time-of-day cosine): **`1.30 kWh`** / **`1.21 kWh`**
  4. `usage_lag_672` (1-week prior load): **`1.27 kWh`** / **`1.64 kWh`**
  5. `usage_lag_96` (24-hour prior load): **`1.08 kWh`** / **`1.23 kWh`**
- **Local Operational Regimes (Champion Baseline `E[f(X)] = 20.09 kWh`)**:
  - **Sunday Idle / Base Load** (`2018-12-16 06:00`, Actual `3.53 kWh` → Pred `4.13 kWh`): Strong negative SHAP pushes from low `usage_lag_1` (`4.07 kWh`) and weekend/off-shift timing keep predictions anchored near base load.
  - **Weekday Morning Ramp-Up** (`2018-12-03 08:30`, Actual `56.84 kWh` → Pred `65.82 kWh`): Upward `usage_lag_1` (`34.99 kWh`), morning `tod_cos`/`tod_sin`, and positive lag momentum anticipate shift startup.
  - **Peak Load** (`2018-12-19 14:15`, Actual `149.18 kWh` → Pred `109.20 kWh`): High `usage_lag_1` (`98.03 kWh`) and afternoon shift features drive a sharp upward adjustment, though sudden production surges remain conservatively damped.

---

## Limitations & Next Steps

1. **Sudden Peak Damping**: As shown in the Peak Load local SHAP case (`149.18 kWh` actual vs. `109.20 kWh` predicted), lag-driven tree models smooth abrupt furnace/mill spikes when `t-1` has not yet peaked. Integrating **planned production/shift schedules** or **quantile loss** (`P90` peak risk bands) would improve peak-demand alerts.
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
