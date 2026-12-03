
import pandas as pd
import numpy as np
from pathlib import Path

# ==================================================
# 1. PROJECT DIRECTORIES
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR = BASE_DIR / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"

TABLE_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. LOAD THE COMPLETE PREPARED DATASET
# ==================================================

input_file = DATA_DIR / "london_temperature_24h_ahead.csv"

df = pd.read_csv(input_file)

df["time"] = pd.to_datetime(df["time"], utc=True)
df["target_time"] = pd.to_datetime(
    df["target_time"], utc=True
)

df = df.sort_values("time").reset_index(drop=True)

print("Dataset loaded successfully.")
print("Original observations:", len(df))


# ==================================================
# 3. CREATE HISTORICAL TEMPERATURE LAG FEATURES
# ==================================================

temperature = df["temperature_2m"]

lag_periods = [0, 1, 2, 3, 6, 12, 24, 48, 72, 168]

for lag in lag_periods:

    if lag == 0:
        df[f"temperature_lag_{lag}"] = temperature
    else:
        df[f"temperature_lag_{lag}"] = temperature.shift(lag)


# ==================================================
# 4. CREATE ROLLING TEMPERATURE FEATURES
# ==================================================

rolling_windows = [3, 6, 12, 24, 48, 168]

for window in rolling_windows:

    df[f"rolling_mean_{window}h"] = (
        temperature.rolling(window=window).mean()
    )

    df[f"rolling_std_{window}h"] = (
        temperature.rolling(window=window).std()
    )


# ==================================================
# 5. CREATE FUTURE CALENDAR FEATURES
# ==================================================

target_hour = df["target_time"].dt.hour
target_day = df["target_time"].dt.dayofweek
target_month = df["target_time"].dt.month
target_dayofyear = df["target_time"].dt.dayofyear

df["target_hour"] = target_hour
df["target_dayofweek"] = target_day
df["target_month"] = target_month
df["target_dayofyear"] = target_dayofyear

# Cyclical encoding of calendar features

df["target_hour_sin"] = np.sin(
    2 * np.pi * target_hour / 24
)

df["target_hour_cos"] = np.cos(
    2 * np.pi * target_hour / 24
)

df["target_day_sin"] = np.sin(
    2 * np.pi * target_day / 7
)

df["target_day_cos"] = np.cos(
    2 * np.pi * target_day / 7
)

df["target_dayofyear_sin"] = np.sin(
    2 * np.pi * target_dayofyear / 365.25
)

df["target_dayofyear_cos"] = np.cos(
    2 * np.pi * target_dayofyear / 365.25
)


# ==================================================
# 6. REMOVE ROWS WITH INCOMPLETE FEATURES
# ==================================================

initial_rows = len(df)

df = df.dropna().reset_index(drop=True)

removed_rows = initial_rows - len(df)

print("\nFeature preparation completed.")
print("Rows removed due to incomplete lag history:", removed_rows)
print("Remaining observations:", len(df))


# ==================================================
# 7. DEFINE INPUT FEATURES AND TARGET
# ==================================================

feature_columns = (
    [f"temperature_lag_{lag}" for lag in lag_periods]
    +
    [
        f"rolling_mean_{window}h"
        for window in rolling_windows
    ]
    +
    [
        f"rolling_std_{window}h"
        for window in rolling_windows
    ]
    +
    [
        "target_hour",
        "target_dayofweek",
        "target_month",
        "target_dayofyear",
        "target_hour_sin",
        "target_hour_cos",
        "target_day_sin",
        "target_day_cos",
        "target_dayofyear_sin",
        "target_dayofyear_cos"
    ]
)

target_column = "temperature_24h_ahead"

required_columns = (
    ["time", "target_time", target_column]
    + feature_columns
)

model_data = df[required_columns].copy()


# ==================================================
# 8. SPLIT DATA CHRONOLOGICALLY
# ==================================================

training_data = model_data[
    model_data["target_time"] < "2024-01-01"
].copy()

validation_data = model_data[
    (model_data["target_time"] >= "2024-01-01")
    &
    (model_data["target_time"] < "2025-01-01")
].copy()

testing_data = model_data[
    (model_data["target_time"] >= "2025-01-01")
    &
    (model_data["target_time"] < "2026-01-01")
].copy()


# ==================================================
# 9. SAVE FEATURE DATASETS
# ==================================================

training_data.to_csv(
    DATA_DIR / "xgboost_training_data.csv",
    index=False
)

validation_data.to_csv(
    DATA_DIR / "xgboost_validation_data.csv",
    index=False
)

testing_data.to_csv(
    DATA_DIR / "xgboost_testing_data.csv",
    index=False
)


# ==================================================
# 10. DISPLAY DATASET SUMMARY
# ==================================================

print("\nXGBOOST DATASET SUMMARY")
print("=" * 50)

print("Training observations:", len(training_data))
print("Validation observations:", len(validation_data))
print("Testing observations:", len(testing_data))

print("\nNumber of input features:", len(feature_columns))

print("\nMissing values in training features:",
      training_data[feature_columns].isna().sum().sum())

print("Missing values in validation features:",
      validation_data[feature_columns].isna().sum().sum())

print("Missing values in testing features:",
      testing_data[feature_columns].isna().sum().sum())

print("\nFiles saved successfully:")
print("xgboost_training_data.csv")
print("xgboost_validation_data.csv")
print("xgboost_testing_data.csv")

print("\nXGBOOST FEATURE PREPARATION COMPLETED.")
