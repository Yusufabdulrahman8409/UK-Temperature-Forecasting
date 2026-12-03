
import pandas as pd
from pathlib import Path

# 1. PROJECT DIRECTORIES
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "raw"
    / "london_hourly_temperature.csv"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. LOAD DATA
df = pd.read_csv(DATA_PATH)

df["time"] = pd.to_datetime(df["time"], utc=True)
df["temperature_2m"] = pd.to_numeric(
    df["temperature_2m"], errors="coerce"
)

df = df.dropna(subset=["time", "temperature_2m"])
df = df.sort_values("time").reset_index(drop=True)

# 3. CREATE 24-HOUR-AHEAD TARGET
df["target_time"] = df["time"] + pd.Timedelta(hours=24)

df["temperature_24h_ahead"] = (
    df["temperature_2m"].shift(-24)
)

# 4. REMOVE ROWS WITHOUT A FUTURE TARGET
forecast_data = df.dropna(
    subset=["temperature_24h_ahead"]
).copy()

# 5. SAVE PROCESSED DATA
output_path = (
    OUTPUT_DIR / "london_temperature_24h_ahead.csv"
)

forecast_data.to_csv(output_path, index=False)

# 6. DISPLAY VERIFICATION RESULTS
print("\n24-HOUR-AHEAD FORECASTING DATA PREPARATION")
print("=" * 55)

print("Original observations:", len(df))
print("Prepared observations:", len(forecast_data))
print("Removed observations:", len(df) - len(forecast_data))

print("\nFirst forecasting example:")
print(forecast_data[
    ["time", "temperature_2m",
     "target_time", "temperature_24h_ahead"]
].head(3).to_string(index=False))

print("\nLast forecasting example:")
print(forecast_data[
    ["time", "temperature_2m",
     "target_time", "temperature_24h_ahead"]
].tail(1).to_string(index=False))

# 7. COMPLETION CHECK
print("\nMissing target values:",
      forecast_data["temperature_24h_ahead"].isna().sum())

print("Prepared dataset saved:", output_path)
print("File exists:", output_path.exists())
