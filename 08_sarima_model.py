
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
# 2. LOAD TRAINING AND VALIDATION DATA
# ==================================================

train = pd.read_csv(DATA_DIR / "training_data.csv")
validation = pd.read_csv(DATA_DIR / "validation_data.csv")

for data in [train, validation]:
    data["time"] = pd.to_datetime(data["time"], utc=True)
    data["target_time"] = pd.to_datetime(
        data["target_time"], utc=True
    )

train = train.sort_values("time").reset_index(drop=True)
validation = validation.sort_values("time").reset_index(drop=True)


# ==================================================
# 3. PREPARE TRAINING SERIES
# ==================================================

y_train = train.set_index("time")["temperature_2m"]
y_train.index = y_train.index.tz_localize(None)
y_train = y_train.asfreq("h")


# ==================================================
# 4. FIT SARIMA MODEL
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

print(fitted_model.summary())


# ==================================================
# 5. GENERATE CORRECT 24-HOUR-AHEAD FORECASTS
# ==================================================

print("\nGENERATING ROLLING 24-HOUR VALIDATION FORECASTS")
print("=" * 55)

updated_results = fitted_model
predictions = []

for i, row in validation.iterrows():

    # Current forecast origin and observed temperature
    origin = row["time"].tz_localize(None)
    current_temperature = float(row["temperature_2m"])

    # Add the temperature observed at the current origin
    new_observation = pd.Series(
        [current_temperature],
        index=pd.DatetimeIndex([origin])
    )

    updated_results = updated_results.extend(
        new_observation
    )

    # Forecast 24 hours ahead and select the final horizon
    forecast = updated_results.forecast(steps=24)

    predicted_temperature = float(forecast.iloc[-1])

    predictions.append(predicted_temperature)

    if (i + 1) % 500 == 0:
        print(
            f"Processed {i + 1} "
            f"of {len(validation)} forecast origins"
        )


# ==================================================
# 6. EVALUATE VALIDATION PERFORMANCE
# ==================================================

actual = validation["temperature_24h_ahead"].to_numpy()
predicted = np.array(predictions)

mae = mean_absolute_error(actual, predicted)

rmse = np.sqrt(
    mean_squared_error(actual, predicted)
)

print("\nSARIMA VALIDATION RESULTS")
print("-" * 45)
print("Observations:", len(actual))
print(f"MAE: {mae:.4f} °C")
print(f"RMSE: {rmse:.4f} °C")


# ==================================================
# 7. SAVE VALIDATION PREDICTIONS
# ==================================================

prediction_data = pd.DataFrame({
    "forecast_origin": validation["time"],
    "target_time": validation["target_time"],
    "actual_temperature": actual,
    "predicted_temperature": predicted
})

prediction_data.to_csv(
    TABLE_DIR / "sarima_validation_predictions.csv",
    index=False
)


# ==================================================
# 8. SAVE VALIDATION METRICS
# ==================================================

metrics = pd.DataFrame({
    "Model": ["SARIMA"],
    "Dataset": ["Validation"],
    "MAE": [mae],
    "RMSE": [rmse]
})

metrics.to_csv(
    TABLE_DIR / "sarima_validation_metrics.csv",
    index=False
)


# ==================================================
# 9. PLOT FIRST SEVEN DAYS
# ==================================================

plot_data = prediction_data.head(168)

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

ax.set_title("SARIMA: Actual vs Predicted Temperature")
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

figure_path = FIGURE_DIR / "06_sarima_validation.png"

plt.savefig(
    figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==================================================
# 10. SAVE TRAINED MODEL
# ==================================================

fitted_model.save(
    MODEL_DIR / "sarima_model.pkl"
)


# ==================================================
# 11. COMPLETION CHECK
# ==================================================

print("\nSARIMA VALIDATION COMPLETED")
print("=" * 50)

print(
    "Predictions saved:",
    (TABLE_DIR / "sarima_validation_predictions.csv").exists()
)

print(
    "Metrics saved:",
    (TABLE_DIR / "sarima_validation_metrics.csv").exists()
)

print(
    "Model saved:",
    (MODEL_DIR / "sarima_model.pkl").exists()
)

print("Chart saved:", figure_path.exists())
