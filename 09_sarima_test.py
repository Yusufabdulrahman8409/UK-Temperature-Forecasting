
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from pathlib import Path
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ==================================================
# 1. PROJECT DIRECTORIES
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"

TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"
MODEL_DIR = OUTPUT_DIR / "models"

for folder in [TABLE_DIR, FIGURE_DIR, MODEL_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. LOAD DATASETS
# ==================================================

train = pd.read_csv(DATA_DIR / "training_data.csv")
validation = pd.read_csv(DATA_DIR / "validation_data.csv")
test = pd.read_csv(DATA_DIR / "testing_data.csv")

for data in [train, validation, test]:
    data["time"] = pd.to_datetime(data["time"], utc=True)
    data["target_time"] = pd.to_datetime(
        data["target_time"], utc=True
    )

train = train.sort_values("time").reset_index(drop=True)
validation = validation.sort_values("time").reset_index(drop=True)
test = test.sort_values("time").reset_index(drop=True)

print("Datasets loaded successfully.")
print("Training observations:", len(train))
print("Validation observations:", len(validation))
print("Testing observations:", len(test))


# ==================================================
# 3. PREPARE TRAINING SERIES
# ==================================================

y_train = train.set_index("time")["temperature_2m"]

y_train.index = y_train.index.tz_localize(None)

y_train = y_train.asfreq("h")

if y_train.isna().any():
    raise ValueError("Training data contains missing hourly values.")

print("\nTraining period:")
print(y_train.index.min(), "to", y_train.index.max())


# ==================================================
# 4. FIT SARIMA MODEL ON TRAINING DATA
# ==================================================

print("\nFITTING SARIMA MODEL")
print("=" * 50)

model = SARIMAX(
    y_train,
    order=(1, 0, 1),
    seasonal_order=(1, 0, 1, 24),
    trend="c",
    enforce_stationarity=False,
    enforce_invertibility=False
)

fitted_model = model.fit(
    disp=False,
    maxiter=100
)

print("SARIMA training completed.")


# ==================================================
# 5. UPDATE MODEL WITH 2024 VALIDATION OBSERVATIONS
# ==================================================

print("\nUPDATING MODEL WITH 2024 OBSERVATIONS")
print("=" * 50)

y_validation = validation.set_index("time")["temperature_2m"]

y_validation.index = y_validation.index.tz_localize(None)

# Confirm that validation observations follow training continuously
expected_validation_index = pd.date_range(
    start=y_train.index[-1] + pd.Timedelta(hours=1),
    periods=len(y_validation),
    freq="h"
)

if not y_validation.index.equals(expected_validation_index):
    raise ValueError(
        "Validation timestamps do not immediately follow "
        "the training timestamps. Check the dataset split."
    )

if y_validation.isna().any():
    raise ValueError("Validation data contains missing temperatures.")

# Explicitly preserve hourly frequency
y_validation.index = expected_validation_index

# Update model state without estimating new parameters
updated_results = fitted_model.extend(y_validation)

print("2024 observations successfully incorporated.")
print("Updated through:", y_validation.index[-1])


# ==================================================
# 6. GENERATE ROLLING 24-HOUR TEST FORECASTS
# ==================================================

print("\nGENERATING 2025 TEST FORECASTS")
print("=" * 50)

predictions = []

for i, row in test.iterrows():

    origin = row["time"].tz_localize(None)

    current_temperature = float(row["temperature_2m"])

    # Confirm the next observation follows the model timeline
    expected_origin = (
        updated_results.model.data.row_labels[-1]
        + pd.Timedelta(hours=1)
    )

    if origin != expected_origin:
        raise ValueError(
            f"Unexpected timestamp at test row {i}. "
            f"Expected {expected_origin}, received {origin}."
        )

    # Create one hourly observation
    new_observation = pd.Series(
        [current_temperature],
        index=pd.date_range(
            start=origin,
            periods=1,
            freq="h"
        )
    )

    # Update state using the observed temperature
    updated_results = updated_results.extend(
        new_observation
    )

    # Forecast 24 hours ahead
    forecast = updated_results.forecast(steps=24)

    predicted_temperature = float(forecast.iloc[-1])

    predictions.append(predicted_temperature)

    if (i + 1) % 500 == 0:
        print(
            f"Processed {i + 1} "
            f"of {len(test)} test observations"
        )


# ==================================================
# 7. EVALUATE TEST PERFORMANCE
# ==================================================

actual = test["temperature_24h_ahead"].to_numpy()

predicted = np.array(predictions)

mae = mean_absolute_error(actual, predicted)

rmse = np.sqrt(
    mean_squared_error(actual, predicted)
)

print("\nSARIMA TEST RESULTS")
print("=" * 50)

print("Observations:", len(actual))
print(f"MAE: {mae:.4f} °C")
print(f"RMSE: {rmse:.4f} °C")


# ==================================================
# 8. SAVE TEST PREDICTIONS
# ==================================================

prediction_data = pd.DataFrame({
    "forecast_origin": test["time"],
    "target_time": test["target_time"],
    "actual_temperature": actual,
    "predicted_temperature": predicted
})

prediction_path = TABLE_DIR / "sarima_test_predictions.csv"

prediction_data.to_csv(
    prediction_path,
    index=False
)


# ==================================================
# 9. SAVE EVALUATION METRICS
# ==================================================

metrics = pd.DataFrame({
    "Model": ["SARIMA"],
    "Dataset": ["Testing"],
    "MAE": [mae],
    "RMSE": [rmse]
})

metrics_path = TABLE_DIR / "sarima_test_metrics.csv"

metrics.to_csv(
    metrics_path,
    index=False
)


# ==================================================
# 10. PLOT FIRST SEVEN DAYS
# ==================================================

plot_data = prediction_data.head(168).copy()

fig, ax = plt.subplots(figsize=(15, 6))

ax.plot(
    plot_data["target_time"],
    plot_data["actual_temperature"],
    label="Actual Temperature"
)

ax.plot(
    plot_data["target_time"],
    plot_data["predicted_temperature"],
    label="SARIMA Forecast",
    linestyle="--"
)

ax.set_title(
    "SARIMA: Actual vs Predicted Temperature (2025 Test)"
)

ax.set_xlabel("Target Time (UTC)")
ax.set_ylabel("Temperature (°C)")

ax.xaxis.set_major_locator(mdates.DayLocator())

ax.xaxis.set_major_formatter(
    mdates.DateFormatter("%d %b")
)

ax.legend()
ax.grid(alpha=0.3)

fig.autofmt_xdate()
plt.tight_layout()

figure_path = FIGURE_DIR / "07_sarima_test.png"

plt.savefig(
    figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==================================================
# 11. COMPLETION SUMMARY
# ==================================================

print("\nSARIMA TEST EVALUATION COMPLETED")
print("=" * 50)

print("Predictions saved:", prediction_path.exists())
print("Metrics saved:", metrics_path.exists())
print("Chart saved:", figure_path.exists())
