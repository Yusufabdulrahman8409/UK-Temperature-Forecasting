# UK Temperature Forecasting – MSc Computing Artefact

## Project overview

This repository contains the Python scripts supplied for the MSc dissertation:

**Comparative Analysis of Statistical and Machine Learning Techniques for Short-Term Weather Forecasting in the United Kingdom**

The project compares three methods for hourly, 24-hour-ahead air-temperature forecasting for a London-area ERA5-Land grid point:

- **Seasonal Naïve** – uses the temperature at the forecast origin as the prediction for the same hour on the following day.
- **SARIMA** – uses SARIMA(1,0,1)(1,0,1,24) with a constant trend.
- **XGBoost** – uses engineered temperature-lag, rolling-statistic and target-calendar features.

The study uses hourly 2-metre air temperature (`temperature_2m`) from 1 January 2020 to 31 December 2025. The data were obtained through the Open-Meteo Historical Weather API using ERA5-Land reanalysis. These are gridded reanalysis estimates, not direct observations from a named weather station.

## Research data and experimental design

| Item | Description |
|---|---|
| Location | London, United Kingdom |
| Requested coordinates | 51.5072° N, 0.1276° W |
| Returned grid point | Approximately 51.5° N, 0.1000° W |
| Elevation | 16 m |
| Variable | 2-metre air temperature (`temperature_2m`) |
| Unit and frequency | °C, hourly |
| Period | 1 January 2020–31 December 2025 |
| Time standard | UTC |
| Original observations | 52,608 |
| Training period | 2020–2023 |
| Validation period | 2024 |
| Independent test period | 2025 |
| Forecast horizon | 24 hours ahead |

The forecasting scripts align predictions and observed temperatures using their target timestamps. The XGBoost feature preparation uses temperature lags up to 168 hours, rolling means and standard deviations, and calendar features with cyclical encodings.

## Repository structure

The uploaded Python scripts should be placed in a folder named `scripts` within the project root. The scripts construct paths relative to their parent project directory, so preserve this arrangement.

```text
UK_Temperature_Forecasting/
├── README.md
├── requirements.txt
├── scripts/
│   ├── 01_download_data.py             # Not included in the files supplied so far
│   ├── 02_validate_data.py
│   ├── 03_exploratory_analysis.py
│   ├── 04_time_series_decomposition.py
│   ├── 05_prepare_forecasting_data.py
│   ├── 06_split_dataset.py
│   ├── 07_seasonal_naive.py
│   ├── 08_sarima_model.py
│   ├── 09_sarima_test.py
│   ├── 10_prepare_xgboost_data.py
│   ├── 11_train_xgboost.py
│   ├── 12_xgboost_feature_importance.py
│   ├── 13_xgboost_test.py
│   ├── 14_model_comparison.py
│   └── 15_diebold_mariano_test.py
├── data/
│   ├── raw/
│   └── processed/
└── outputs/
    ├── figures/
    ├── tables/
    └── models/
```

The folder tree above describes the expected project organisation. The `01_download_data.py` script was not among the uploaded files. The raw CSV and JSON data files are also required by the validation and analysis scripts. Add the original downloader and/or the data files before claiming that the complete workflow can be run from a fresh copy of this repository.

## Script guide and execution order

Run the scripts from the project root, using the commands below. The numbered scripts are designed as a workflow; later scripts depend on files created by earlier scripts.

| Script | Purpose |
|---|---|
| `02_validate_data.py` | Loads the raw hourly CSV and API metadata JSON; reports record coverage, missing values, duplicate timestamps and broad temperature screening checks. |
| `03_exploratory_analysis.py` | Produces daily, monthly and hourly temperature summaries and charts. |
| `04_time_series_decomposition.py` | Decomposes daily mean temperature using an additive model with a 365-day seasonal period. |
| `05_prepare_forecasting_data.py` | Creates the 24-hour-ahead target and saves the prepared forecasting dataset. |
| `06_split_dataset.py` | Splits observations chronologically into training, validation and test datasets using target timestamps. |
| `07_seasonal_naive.py` | Evaluates the Seasonal Naïve benchmark on validation and test data and saves predictions, metrics and a chart. |
| `08_sarima_model.py` | Fits the SARIMA model on training data and generates rolling 24-hour validation forecasts. |
| `09_sarima_test.py` | Fits SARIMA on training data, incorporates validation observations into the model state, and generates rolling 24-hour test forecasts without re-estimating parameters. |
| `10_prepare_xgboost_data.py` | Creates lag, rolling-statistic and calendar features and saves chronological XGBoost datasets. |
| `11_train_xgboost.py` | Trains XGBoost on the training dataset, evaluates validation performance, and saves the model and feature-importance table. |
| `12_xgboost_feature_importance.py` | Produces and saves a feature-importance chart and top-feature table. |
| `13_xgboost_test.py` | Applies the saved XGBoost model to the test feature dataset and saves predictions, metrics and a chart. |
| `14_model_comparison.py` | Combines test metrics for the three models and produces a comparison table and chart. |
| `15_diebold_mariano_test.py` | Aligns the three sets of test predictions by target timestamp and performs pairwise Diebold–Mariano comparisons. |

Example command (run from the project root):

```bash
python scripts/02_validate_data.py
```

Continue with the next script in the workflow after checking that the expected input and output files exist. The data-download step must be completed before running the validation script.

## Input files

The supplied validation and modelling scripts expect the following raw files:

```text
data/raw/london_hourly_temperature.csv
data/raw/london_temperature_raw.json
```

The first is the hourly temperature dataset. The second contains API metadata used by the validation script. Ensure these files are present at the specified locations.

The scripts also create or read processed datasets under `data/processed/`, including:

- `london_temperature_24h_ahead.csv`
- `training_data.csv`
- `validation_data.csv`
- `testing_data.csv`
- `xgboost_training_data.csv`
- `xgboost_validation_data.csv`
- `xgboost_testing_data.csv`

## Model specifications

### Seasonal Naïve

The prediction for the target 24 hours after the forecast origin is the temperature observed at the origin.

### SARIMA

The supplied SARIMA scripts specify:

- Non-seasonal order: `(1, 0, 1)`
- Seasonal order: `(1, 0, 1, 24)`
- Trend: constant (`c`)

The model is estimated on the 2020–2023 training data. The test script then incorporates the 2024 validation observations into the model state before generating the 2025 test forecasts. The estimated parameters are not re-fitted during this updating procedure. The selected specification was not established through an exhaustive search of all SARIMA orders.

### XGBoost

The supplied training script uses:

- `n_estimators=600`
- `learning_rate=0.03`
- `max_depth=6`
- `min_child_weight=3`
- `subsample=0.8`
- `colsample_bytree=0.8`
- `reg_lambda=1.0`
- `random_state=42`
- `objective="reg:squarederror"`

The feature preparation script creates temperature lags, rolling means and standard deviations, and calendar variables for the forecast target time. The model is trained on the training period and is not retrained on the test set.

## Evaluation

The scripts calculate:

- **Mean Absolute Error (MAE)**, in °C.
- **Root Mean Squared Error (RMSE)**, in °C.

The Diebold–Mariano script compares the models using absolute and squared forecast-error losses. It aligns predictions by target timestamp and checks that the common test set contains 8,760 consecutive hourly targets. The implementation also applies a Bartlett-weighted HAC variance estimate, a maximum lag of 23, the Harvey–Leybourne–Newbold correction and Holm adjustment across six comparisons.

## Reported 2025 test results

The dissertation reports the following independent test results:

| Model | MAE (°C) | RMSE (°C) |
|---|---:|---:|
| Seasonal Naïve | 2.0477 | 2.7174 |
| SARIMA | **1.9208** | **2.5118** |
| XGBoost | 2.0296 | 2.6274 |

SARIMA recorded the lowest test MAE and RMSE among the three methods. These are the reported dissertation results; rerunning the scripts should be used to verify that the supplied data, environment and code reproduce them.

## Installation

Use a Python installation compatible with the libraries below. From the project root, create and activate a virtual environment.

**Windows Command Prompt**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

A `requirements.txt` can contain the following direct dependencies:

```text
pandas
numpy
matplotlib
statsmodels
scikit-learn
xgboost
joblib
scipy
requests
seaborn
```

For strict reproducibility, record the exact package versions used in the final tested environment, for example by exporting the environment with `python -m pip freeze`.

## Outputs

The scripts save charts, tables and model files under the `outputs` directory. Depending on the script, these include:

- Exploratory temperature charts and time-series decomposition.
- Seasonal Naïve, SARIMA and XGBoost prediction files.
- Model performance metrics and comparison tables.
- XGBoost feature-importance outputs.
- The saved XGBoost model.
- Diebold–Mariano test results.

Keep generated outputs clearly separated from source scripts and raw data.

## Limitations

- The study uses one London-area ERA5-Land grid point.
- Only hourly 2-metre air temperature is analysed.
- The forecast horizon is fixed at 24 hours.
- The comparison is limited to Seasonal Naïve, SARIMA and XGBoost.
- The SARIMA order and XGBoost hyperparameters were not selected through exhaustive searches.
- SARIMA residual diagnostics indicated remaining autocorrelation, non-normality and heteroskedasticity.

## Academic and repository information

**Dissertation title:** Comparative Analysis of Statistical and Machine Learning Techniques for Short-Term Weather Forecasting in the United Kingdom

**Student name:** [Insert student name]

**Banner ID:** [Insert Banner ID]

**Programme:** MSc Information Technology with Financial Technology

**Institution:** University of the West of Scotland

**Submission date:** [Insert date]

This repository accompanies the dissertation and is provided for academic review of the implemented computing artefact. Before submission, ensure that all required input data, the original data-download script, dependencies and execution instructions are included and that the repository sharing permissions allow the markers to access the files.
