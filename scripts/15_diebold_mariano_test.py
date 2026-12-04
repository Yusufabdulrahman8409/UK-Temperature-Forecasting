
import pandas as pd
import numpy as np

from pathlib import Path
from scipy.stats import t


# ==================================================
# 1. PROJECT DIRECTORIES
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

TABLE_DIR = BASE_DIR / "outputs" / "tables"

TABLE_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. LOAD FORECAST PREDICTIONS
# ==================================================

files = {
    "Seasonal Naive": "seasonal_naive_test_predictions.csv",
    "SARIMA": "sarima_test_predictions.csv",
    "XGBoost": "xgboost_test_predictions.csv"
}


def load_predictions(model_name, filename):

    path = TABLE_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {path}"
        )

    data = pd.read_csv(path)

    print(f"\n{model_name} columns:")
    print(data.columns.tolist())

    # Identify target timestamp
    time_candidates = [
        "target_time",
        "forecast_time",
        "time"
    ]

    time_col = next(
        (c for c in time_candidates if c in data.columns),
        None
    )

    # Identify actual temperature
    actual_candidates = [
        "actual_temperature",
        "actual",
        "temperature_actual",
        "temperature_24h_ahead"
    ]

    actual_col = next(
        (c for c in actual_candidates if c in data.columns),
        None
    )

    # Identify predicted temperature
    prediction_candidates = [
        "predicted_temperature",
        "predicted",
        "forecast",
        "prediction",
        "forecast_temperature"
    ]

    prediction_col = next(
        (c for c in prediction_candidates if c in data.columns),
        None
    )

    if time_col is None:
        raise ValueError(
            f"Could not identify target timestamp in {filename}"
        )

    if actual_col is None:
        raise ValueError(
            f"Could not identify actual temperature in {filename}"
        )

    if prediction_col is None:
        raise ValueError(
            f"Could not identify predicted temperature in {filename}"
        )

    result = data[
        [time_col, actual_col, prediction_col]
    ].copy()

    result.columns = [
        "target_time",
        "actual_temperature",
        "predicted_temperature"
    ]

    result["target_time"] = pd.to_datetime(
        result["target_time"],
        utc=True
    )

    result["actual_temperature"] = pd.to_numeric(
        result["actual_temperature"],
        errors="coerce"
    )

    result["predicted_temperature"] = pd.to_numeric(
        result["predicted_temperature"],
        errors="coerce"
    )

    result = result.dropna()

    result = result.sort_values(
        "target_time"
    ).reset_index(drop=True)

    if result["target_time"].duplicated().any():
        raise ValueError(
            f"Duplicate target timestamps in {filename}"
        )

    return result


forecasts = {}

for model_name, filename in files.items():

    forecasts[model_name] = load_predictions(
        model_name,
        filename
    )


# ==================================================
# 3. ALIGN ALL FORECASTS BY TARGET TIME
# ==================================================

aligned = forecasts["SARIMA"].rename(
    columns={
        "actual_temperature": "actual_sarima",
        "predicted_temperature": "sarima_prediction"
    }
)

for model_name in ["Seasonal Naive", "XGBoost"]:

    short_name = (
        "naive" if model_name == "Seasonal Naive"
        else "xgboost"
    )

    other = forecasts[model_name].rename(
        columns={
            "actual_temperature": f"actual_{short_name}",
            "predicted_temperature": f"{short_name}_prediction"
        }
    )

    aligned = aligned.merge(
        other,
        on="target_time",
        how="inner"
    )

# Verify actual values agree across models
for column in ["actual_naive", "actual_xgboost"]:

    if not np.allclose(
        aligned["actual_sarima"],
        aligned[column],
        atol=1e-8
    ):
        raise ValueError(
            "Actual temperatures do not match across models."
        )

aligned = aligned.sort_values(
    "target_time"
).reset_index(drop=True)

if len(aligned) != 8760:
    raise ValueError(
        f"Expected 8760 aligned test forecasts, "
        f"but found {len(aligned)}. "
        "Check the prediction files and timestamps."
    )

time_differences = (
    aligned["target_time"].diff().dropna()
)

if not (time_differences == pd.Timedelta(hours=1)).all():
    raise ValueError(
        "The aligned forecast timestamps are not consecutive hourly observations."
    )

actual = aligned["actual_sarima"].to_numpy()

print("\nFORECAST ALIGNMENT CHECK")
print("=" * 55)
print("Aligned observations:", len(aligned))
print("First target:", aligned["target_time"].iloc[0])
print("Last target:", aligned["target_time"].iloc[-1])
print("Hourly continuity: Confirmed")
print("Actual temperatures: Identical across models")


# ==================================================
# 4. DIEBOLD-MARIANO TEST WITH HAC VARIANCE
# ==================================================

def diebold_mariano_hac(
    actual,
    forecast_a,
    forecast_b,
    horizon=24,
    loss="absolute"
):

    error_a = actual - forecast_a
    error_b = actual - forecast_b

    if loss == "absolute":
        loss_a = np.abs(error_a)
        loss_b = np.abs(error_b)

    elif loss == "squared":
        loss_a = error_a ** 2
        loss_b = error_b ** 2

    else:
        raise ValueError("Unsupported loss function.")

    # Positive differential means model A has higher loss
    differential = loss_a - loss_b

    n = len(differential)

    # HAC/Newey-West long-run variance
    # Maximum lag = forecast horizon - 1
    max_lag = horizon - 1

    demeaned = differential - np.mean(differential)

    long_run_variance = np.sum(demeaned ** 2) / n

    for lag in range(1, max_lag + 1):

        autocovariance = np.sum(
            demeaned[lag:] * demeaned[:-lag]
        ) / n

        bartlett_weight = 1 - (
            lag / (max_lag + 1)
        )

        long_run_variance += (
            2 * bartlett_weight * autocovariance
        )

    if long_run_variance <= 0:
        raise ValueError(
            "Non-positive HAC variance encountered."
        )

    # Uncorrected DM statistic
    dm_statistic = (
        np.mean(differential)
        /
        np.sqrt(long_run_variance / n)
    )

    # Harvey-Leybourne-Newbold correction
    hln_factor = np.sqrt(
        (
            n + 1 - 2 * horizon
            + horizon * (horizon - 1) / n
        ) / n
    )

    corrected_statistic = dm_statistic * hln_factor

    # Two-sided p-value using t distribution
    p_value = 2 * t.sf(
        abs(corrected_statistic),
        df=n - 1
    )

    return {
        "DM_statistic": corrected_statistic,
        "p_value": p_value,
        "mean_loss_difference": np.mean(differential),
        "observations": n,
        "HAC_lags": max_lag,
        "HLN_factor": hln_factor
    }


# ==================================================
# 5. PAIRWISE MODEL COMPARISONS
# ==================================================

comparisons = [
    ("SARIMA", "Seasonal Naive", "sarima_prediction", "naive_prediction"),
    ("SARIMA", "XGBoost", "sarima_prediction", "xgboost_prediction"),
    ("XGBoost", "Seasonal Naive", "xgboost_prediction", "naive_prediction")
]

results = []

for model_a, model_b, column_a, column_b in comparisons:

    for loss_type in ["absolute", "squared"]:

        result = diebold_mariano_hac(
            actual=actual,
            forecast_a=aligned[column_a].to_numpy(),
            forecast_b=aligned[column_b].to_numpy(),
            horizon=24,
            loss=loss_type
        )

        results.append({
            "Model A": model_a,
            "Model B": model_b,
            "Loss Function": loss_type,
            **result
        })


# ==================================================
# 6. ADJUST FOR MULTIPLE COMPARISONS
# ==================================================

results_df = pd.DataFrame(results)

# Holm adjustment across all six tests
p_values = results_df["p_value"].to_numpy()

order = np.argsort(p_values)

adjusted = np.empty(len(p_values))

running_max = 0.0

for rank, index in enumerate(order):

    adjusted_value = (
        (len(p_values) - rank) * p_values[index]
    )

    running_max = max(
        running_max,
        adjusted_value
    )

    adjusted[index] = min(
        running_max,
        1.0
    )

results_df["Holm_adjusted_p"] = adjusted

results_df["Significant_5_percent"] = (
    results_df["Holm_adjusted_p"] < 0.05
)


# ==================================================
# 7. DISPLAY RESULTS
# ==================================================

print("\nDIEBOLD-MARIANO TEST RESULTS")
print("=" * 75)

print(
    results_df[
        [
            "Model A",
            "Model B",
            "Loss Function",
            "DM_statistic",
            "p_value",
            "Holm_adjusted_p",
            "Significant_5_percent"
        ]
    ].to_string(
        index=False,
        formatters={
            "DM_statistic": "{:.4f}".format,
            "p_value": "{:.6g}".format,
            "Holm_adjusted_p": "{:.6g}".format
        }
    )
)


# ==================================================
# 8. SAVE RESULTS
# ==================================================

output_path = (
    TABLE_DIR / "diebold_mariano_results.csv"
)

results_df.to_csv(
    output_path,
    index=False
)

print("\nSTATISTICAL COMPARISON COMPLETED")
print("=" * 55)
print("Results saved:", output_path.exists())


# ==================================================
# 9. INTERPRETATION GUIDE
# ==================================================

print("\nINTERPRETATION GUIDE")
print("-" * 55)
print("Negative DM statistic: Model A has lower average loss.")
print("Positive DM statistic: Model B has lower average loss.")
print("Adjusted p-value below 0.05: Significant difference.")
print("Adjusted p-value at or above 0.05: No significant difference.")
print("All tests are two-sided.")
