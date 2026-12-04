
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ==================================================
# 1. PROJECT DIRECTORIES
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"

TABLE_DIR = OUTPUT_DIR / "tables"
MODEL_DIR = OUTPUT_DIR / "models"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. LOAD TRAINING AND VALIDATION DATA
# ==================================================

train = pd.read_csv(DATA_DIR / "xgboost_training_data.csv")
validation = pd.read_csv(DATA_DIR / "xgboost_validation_data.csv")

print("Datasets loaded successfully.")
print("Training observations:", len(train))
print("Validation observations:", len(validation))


# ==================================================
# 3. DEFINE FEATURES AND TARGET
# ==================================================

excluded_columns = [
    "time",
    "target_time",
    "temperature_24h_ahead"
]

feature_columns = [
    column for column in train.columns
    if column not in excluded_columns
]

X_train = train[feature_columns]
y_train = train["temperature_24h_ahead"]

X_validation = validation[feature_columns]
y_validation = validation["temperature_24h_ahead"]

print("\nNumber of input features:", len(feature_columns))


# ==================================================
# 4. INITIALISE XGBOOST MODEL
# ==================================================

print("\nINITIALISING XGBOOST MODEL")
print("=" * 50)

xgb_model = XGBRegressor(
    objective="reg:squarederror",
    n_estimators=600,
    learning_rate=0.03,
    max_depth=6,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    eval_metric="rmse"
)


# ==================================================
# 5. TRAIN MODEL
# ==================================================

print("\nTRAINING XGBOOST MODEL")
print("=" * 50)

xgb_model.fit(
    X_train,
    y_train,
    eval_set=[(X_validation, y_validation)],
    verbose=False
)

print("XGBoost training completed.")


# ==================================================
# 6. VALIDATION PREDICTIONS
# ==================================================

print("\nGENERATING VALIDATION PREDICTIONS")

validation_predictions = xgb_model.predict(X_validation)

mae = mean_absolute_error(
    y_validation,
    validation_predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_validation,
        validation_predictions
    )
)

print("\nXGBOOST VALIDATION RESULTS")
print("=" * 50)

print("Observations:", len(y_validation))
print(f"MAE: {mae:.4f} °C")
print(f"RMSE: {rmse:.4f} °C")


# ==================================================
# 7. SAVE VALIDATION PREDICTIONS
# ==================================================

prediction_data = pd.DataFrame({
    "forecast_origin": validation["time"],
    "target_time": validation["target_time"],
    "actual_temperature": y_validation,
    "predicted_temperature": validation_predictions
})

prediction_data.to_csv(
    TABLE_DIR / "xgboost_validation_predictions.csv",
    index=False
)


# ==================================================
# 8. SAVE VALIDATION METRICS
# ==================================================

metrics = pd.DataFrame({
    "Model": ["XGBoost"],
    "Dataset": ["Validation"],
    "MAE": [mae],
    "RMSE": [rmse]
})

metrics.to_csv(
    TABLE_DIR / "xgboost_validation_metrics.csv",
    index=False
)


# ==================================================
# 9. SAVE TRAINED MODEL
# ==================================================

joblib.dump(
    xgb_model,
    MODEL_DIR / "xgboost_model.pkl"
)


# ==================================================
# 10. SAVE FEATURE IMPORTANCE
# ==================================================

importance = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": xgb_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

importance.to_csv(
    TABLE_DIR / "xgboost_feature_importance.csv",
    index=False
)


# ==================================================
# 11. COMPLETION SUMMARY
# ==================================================

print("\nXGBOOST TRAINING COMPLETED")
print("=" * 50)

print("Validation predictions saved.")
print("Validation metrics saved.")
print("Trained model saved.")
print("Feature importance saved.")
