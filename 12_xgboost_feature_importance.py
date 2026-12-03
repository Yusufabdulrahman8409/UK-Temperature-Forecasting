
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import joblib

# ==================================================
# 1. PROJECT DIRECTORIES
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

TABLE_DIR = BASE_DIR / "outputs" / "tables"
FIGURE_DIR = BASE_DIR / "outputs" / "figures"
MODEL_DIR = BASE_DIR / "outputs" / "models"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. LOAD TRAINED XGBOOST MODEL
# ==================================================

model_path = MODEL_DIR / "xgboost_model.pkl"

xgb_model = joblib.load(model_path)

print("XGBoost model loaded successfully.")


# ==================================================
# 3. LOAD FEATURE IMPORTANCE DATA
# ==================================================

importance_path = TABLE_DIR / "xgboost_feature_importance.csv"

importance = pd.read_csv(importance_path)

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 15 IMPORTANT FEATURES")
print("=" * 50)

print(importance.head(15).to_string(index=False))


# ==================================================
# 4. PLOT TOP 15 FEATURES
# ==================================================

top_features = importance.head(15).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(11, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("XGBoost Feature Importance")
plt.xlabel("Feature Importance Score")
plt.ylabel("Input Features")

plt.grid(axis="x", alpha=0.3)

plt.tight_layout()

figure_path = FIGURE_DIR / "08_xgboost_feature_importance.png"

plt.savefig(
    figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==================================================
# 5. SAVE TOP 15 FEATURES
# ==================================================

top_features_output = TABLE_DIR / "xgboost_top15_features.csv"

importance.head(15).to_csv(
    top_features_output,
    index=False
)


# ==================================================
# 6. COMPLETION SUMMARY
# ==================================================

print("\nFEATURE IMPORTANCE ANALYSIS COMPLETED")
print("=" * 50)

print("Chart saved:", figure_path.exists())
print("Top 15 features saved:", top_features_output.exists())
