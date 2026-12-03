
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path


# ==================================================
# 1. PROJECT DIRECTORIES
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

TABLE_DIR = BASE_DIR / "outputs" / "tables"
FIGURE_DIR = BASE_DIR / "outputs" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. LOAD MODEL TEST METRICS
# ==================================================

seasonal = pd.read_csv(
    TABLE_DIR / "seasonal_naive_metrics.csv"
)

sarima = pd.read_csv(
    TABLE_DIR / "sarima_test_metrics.csv"
)

xgboost = pd.read_csv(
    TABLE_DIR / "xgboost_test_metrics.csv"
)

print("All model metrics loaded successfully.")


# ==================================================
# 3. STANDARDISE METRIC INFORMATION
# ==================================================

seasonal_result = seasonal[
    seasonal["Dataset"].str.lower() == "testing"
]

comparison = pd.concat(
    [
        seasonal_result,
        sarima,
        xgboost
    ],
    ignore_index=True
)

comparison = comparison[
    ["Model", "Dataset", "MAE", "RMSE"]
]

comparison["Dataset"] = "2025 Test"

comparison = comparison.sort_values(
    by="MAE"
).reset_index(drop=True)


# ==================================================
# 4. DISPLAY MODEL COMPARISON
# ==================================================

print("\n2025 MODEL PERFORMANCE COMPARISON")
print("=" * 55)

print(
    comparison.to_string(
        index=False,
        formatters={
            "MAE": "{:.4f}".format,
            "RMSE": "{:.4f}".format
        }
    )
)


# ==================================================
# 5. IDENTIFY BEST MODEL
# ==================================================

best_mae_model = comparison.loc[
    comparison["MAE"].idxmin(), "Model"
]

best_rmse_model = comparison.loc[
    comparison["RMSE"].idxmin(), "Model"
]

print("\nBEST MODEL")
print("=" * 55)

print("Lowest MAE:", best_mae_model)
print("Lowest RMSE:", best_rmse_model)


# ==================================================
# 6. SAVE COMPARISON TABLE
# ==================================================

comparison_path = (
    TABLE_DIR / "model_comparison_2025.csv"
)

comparison.to_csv(
    comparison_path,
    index=False
)


# ==================================================
# 7. CREATE COMPARISON CHART
# ==================================================

x = np.arange(len(comparison))
width = 0.35

fig, ax = plt.subplots(figsize=(11, 6))

ax.bar(
    x - width / 2,
    comparison["MAE"],
    width,
    label="MAE"
)

ax.bar(
    x + width / 2,
    comparison["RMSE"],
    width,
    label="RMSE"
)

ax.set_title(
    "Comparison of Forecasting Models (2025 Test)"
)

ax.set_xlabel("Forecasting Models")
ax.set_ylabel("Forecasting Error (°C)")

ax.set_xticks(x)
ax.set_xticklabels(comparison["Model"])

ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

figure_path = (
    FIGURE_DIR / "10_model_comparison.png"
)

plt.savefig(
    figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==================================================
# 8. COMPLETION SUMMARY
# ==================================================

print("\nMODEL COMPARISON COMPLETED")
print("=" * 55)

print("Comparison table saved:", comparison_path.exists())
print("Comparison chart saved:", figure_path.exists())
