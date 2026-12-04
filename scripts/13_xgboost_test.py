
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import joblib

from pathlib import Path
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

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. LOAD TEST DATA AND TRAINED MODEL
# ==================================================

test = pd.read_csv(
    DATA_DIR / "xgboost_testing_data.csv"
)

model = joblib.load(
    MODEL_DIR / "xgboost_model.pkl"
)

test["time"] = pd.to_datetime(
    test["time"], utc=True
)

test["target_time"] = pd.to_datetime(
    test["target_time"], utc=True
)

print("Test dataset and trained model loaded.")
print("Test observations:", len(test))


# ==================================================
# 3. PREPARE TEST FEATURES
# ==================================================

excluded_columns = [
    "time",
    "target_time",
    "temperature_24h_ahead"
]

feature_columns = [
    column for column in test.columns
    if column not in excluded_columns
]

X_test = test[feature_columns]

y_test = test["temperature_24h_ahead"]

print("Number of input features:", len(feature_columns))


# ==================================================
# 4. GENERATE TEST PREDICTIONS
# ==================================================

print("\nGENERATING 2025 XGBOOST PREDICTIONS")
print("=" * 50)

predictions = model.predict(X_test)


# ==================================================
# 5. EVALUATE MODEL PERFORMANCE
# ==================================================

mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)

print("\nXGBOOST TEST RESULTS")
print("=" * 50)

print("Observations:", len(y_test))
print(f"MAE: {mae:.4f} °C")
print(f"RMSE: {rmse:.4f} °C")


# ==================================================
# 6. SAVE TEST PREDICTIONS
# ==================================================

prediction_data = pd.DataFrame({
    "forecast_origin": test["time"],
    "target_time": test["target_time"],
    "actual_temperature": y_test,
    "predicted_temperature": predictions
})

prediction_path = (
    TABLE_DIR / "xgboost_test_predictions.csv"
)

prediction_data.to_csv(
    prediction_path,
    index=False
)


# ==================================================
# 7. SAVE TEST METRICS
# ==================================================

metrics = pd.DataFrame({
    "Model": ["XGBoost"],
    "Dataset": ["Testing"],
    "MAE": [mae],
    "RMSE": [rmse]
})

metrics_path = TABLE_DIR / "xgboost_test_metrics.csv"

metrics.to_csv(
    metrics_path,
    index=False
)


# ==================================================
# 8. PLOT FIRST SEVEN DAYS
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
    label="XGBoost Forecast",
    linestyle="--"
)

ax.set_title(
    "XGBoost: Actual vs Predicted Temperature (2025 Test)"
)

ax.set_xlabel("Target Time (UTC)")
ax.set_ylabel("Temperature (°C)")

ax.xaxis.set_major_locator(
    mdates.DayLocator()
)

ax.xaxis.set_major_formatter(
    mdates.DateFormatter("%d %b")
)

ax.legend()
ax.grid(alpha=0.3)

fig.autofmt_xdate()
plt.tight_layout()

figure_path = (
    FIGURE_DIR / "09_xgboost_test.png"
)

plt.savefig(
    figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==================================================
# 9. COMPLETION SUMMARY
# ==================================================

print("\nXGBOOST TEST EVALUATION COMPLETED")
print("=" * 50)

print("Predictions saved:", prediction_path.exists())
print("Metrics saved:", metrics_path.exists())
print("Chart saved:", figure_path.exists())
