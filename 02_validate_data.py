
import pandas as pd
import json
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

CSV_PATH = BASE_DIR / "data" / "raw" / "london_hourly_temperature.csv"
JSON_PATH = BASE_DIR / "data" / "raw" / "london_temperature_raw.json"

# ==========================================
# 2. LOAD DATA
# ==========================================

df = pd.read_csv(CSV_PATH)
df["time"] = pd.to_datetime(df["time"], utc=True)

with open(JSON_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)

# ==========================================
# 3. DATASET OVERVIEW
# ==========================================

print("\nDATASET OVERVIEW")
print("=" * 50)

print("Total records:", len(df))
print("Total columns:", len(df.columns))
print("Columns:", list(df.columns))

# ==========================================
# 4. DATE COVERAGE
# ==========================================

print("\nDATE COVERAGE")
print("=" * 50)

print("First timestamp:", df["time"].min())
print("Last timestamp:", df["time"].max())

print("Expected start:",
      pd.Timestamp("2020-01-01 00:00:00", tz="UTC"))

print("Expected end:",
      pd.Timestamp("2025-12-31 23:00:00", tz="UTC"))

# ==========================================
# 5. LOCATION AND API METADATA
# ==========================================

print("\nLOCATION AND API INFORMATION")
print("=" * 50)

print("Requested latitude: 51.5072")
print("Returned latitude:", metadata.get("latitude"))

print("Requested longitude: -0.1276")
print("Returned longitude:", metadata.get("longitude"))

print("Timezone:", metadata.get("timezone"))
print("Timezone abbreviation:",
      metadata.get("timezone_abbreviation"))

print("Elevation:", metadata.get("elevation"))
print("Hourly units:", metadata.get("hourly_units"))

# ==========================================
# 6. DATA QUALITY CHECKS
# ==========================================

print("\nDATA QUALITY")
print("=" * 50)

print("Missing temperatures:",
      df["temperature_2m"].isna().sum())

print("Duplicate timestamps:",
      df["time"].duplicated().sum())

print("Duplicate complete rows:",
      df.duplicated().sum())

expected_range = pd.date_range(
    start="2020-01-01 00:00:00",
    end="2025-12-31 23:00:00",
    freq="h",
    tz="UTC"
)

missing_timestamps = expected_range.difference(df["time"])

print("Expected timestamps:", len(expected_range))
print("Missing timestamps:", len(missing_timestamps))

# ==========================================
# 7. TEMPERATURE VALIDATION
# ==========================================

print("\nTEMPERATURE STATISTICS")
print("=" * 50)

print(df["temperature_2m"].describe())

print("\nTemperature outside broad screening range (-30 to 50 C):")

unusual = df[
    (df["temperature_2m"] < -30) |
    (df["temperature_2m"] > 50)
]

print(unusual)

# ==========================================
# 8. FINAL VALIDATION SUMMARY
# ==========================================

print("\nVALIDATION COMPLETE")
print("=" * 50)

print("Dataset loaded successfully.")
print("No records have been modified or removed.")
