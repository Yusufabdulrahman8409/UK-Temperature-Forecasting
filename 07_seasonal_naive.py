
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

# 1. PROJECT DIRECTORIES
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# 2. LOAD VALIDATION AND TEST DATA
validation_data = pd.read_csv(
    DATA_DIR / "validation_data.csv"
)

test_data = pd.read_csv(
    DATA_DIR / "testing_data.csv"
)

for data in [validation_data, test_data]:
    data["time"] = pd.to_datetime(data["time"], utc=True)
    data["target_time"] = pd.to_datetime(
        data["target_time"], utc=True
    )

# 3. DEFINE SEASONAL-NAIVE FORECASTING FUNCTION
def evaluate_seasonal_naive(data, dataset_name):

    actual = data["temperature_24h_ahead"]

    predicted = data["temperature_2m"]

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(mean_squared_error(actual, predicted))

    predictions = pd.DataFrame({
        "forecast_origin": data["time"],
        "target_time": data["target_time"],
        "actual_temperature": actual,
        "predicted_temperature": predicted
    })

    print(f"\n{dataset_name.upper()} RESULTS")
    print("-" * 40)
    print(f"Observations: {len(data)}")
    print(f"MAE: {mae:.4f} °C")
    print(f"RMSE: {rmse:.4f} °C")

    return mae, rmse, predictions


# 4. EVALUATE VALIDATION DATA
val_mae, val_rmse, val_predictions = (
    evaluate_seasonal_naive(
        validation_data, "Validation"
    )
)

# 5. EVALUATE TEST DATA
test_mae, test_rmse, test_predictions = (
    evaluate_seasonal_naive(
        test_data, "Testing"
    )
)

# 6. SAVE FORECAST PREDICTIONS
val_predictions.to_csv(
    TABLE_DIR / "seasonal_naive_validation_predictions.csv",
    index=False
)

test_predictions.to_csv(
    TABLE_DIR / "seasonal_naive_test_predictions.csv",
    index=False
)

# 7. SAVE PERFORMANCE METRICS
metrics = pd.DataFrame({
    "Dataset": ["Validation", "Testing"],
    "MAE": [val_mae, test_mae],
    "RMSE": [val_rmse, test_rmse]
})

metrics.to_csv(
    TABLE_DIR / "seasonal_naive_metrics.csv",
    index=False
)

# 8. PLOT FIRST SEVEN DAYS OF TEST PREDICTIONS
plot_data = test_predictions.head(24 * 7)

plt.figure(figsize=(15, 6))

plt.plot(
    plot_data["target_time"],
    plot_data["actual_temperature"],
    label="Actual Temperature",
    linewidth=1.5
)

plt.plot(
    plot_data["target_time"],
    plot_data["predicted_temperature"],
    label="Seasonal Naive Forecast",
    linewidth=1.5,
    linestyle="--"
)

plt.title(
    "Seasonal Naive: Actual vs Predicted Temperature"
)

plt.xlabel("Target Time (UTC)")
plt.ylabel("Temperature (°C)")
plt.legend()
plt.grid(alpha=0.3)
plt.xticks(rotation=30)
plt.tight_layout()

figure_path = (
    FIGURE_DIR / "05_seasonal_naive_forecast.png"
)

plt.savefig(figure_path, dpi=300, bbox_inches="tight")
plt.show()

# 9. COMPLETION CHECK
print("\nSEASONAL NAIVE MODEL COMPLETED")
print("=" * 50)

print("Metrics file exists:",
      (TABLE_DIR / "seasonal_naive_metrics.csv").exists())

print("Test predictions saved:",
      (TABLE_DIR / "seasonal_naive_test_predictions.csv").exists())

print("Forecast chart exists:", figure_path.exists())
