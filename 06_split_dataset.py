
import pandas as pd
from pathlib import Path

# 1. PROJECT DIRECTORIES
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "processed"
    / "london_temperature_24h_ahead.csv"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. LOAD PREPARED DATASET
df = pd.read_csv(DATA_PATH)

df["time"] = pd.to_datetime(df["time"], utc=True)
df["target_time"] = pd.to_datetime(
    df["target_time"], utc=True
)

df = df.sort_values("time").reset_index(drop=True)

# 3. DEFINE CHRONOLOGICAL SPLIT BOUNDARIES
train_end = pd.Timestamp("2024-01-01", tz="UTC")
validation_end = pd.Timestamp("2025-01-01", tz="UTC")
test_end = pd.Timestamp("2026-01-01", tz="UTC")

# 4. SPLIT USING TARGET TIMESTAMPS
train_data = df[df["target_time"] < train_end].copy()

validation_data = df[
    (df["target_time"] >= train_end) &
    (df["target_time"] < validation_end)
].copy()

test_data = df[
    (df["target_time"] >= validation_end) &
    (df["target_time"] < test_end)
].copy()

# 5. SAVE THE THREE DATASETS
train_path = OUTPUT_DIR / "training_data.csv"
validation_path = OUTPUT_DIR / "validation_data.csv"
test_path = OUTPUT_DIR / "testing_data.csv"

train_data.to_csv(train_path, index=False)
validation_data.to_csv(validation_path, index=False)
test_data.to_csv(test_path, index=False)

# 6. DISPLAY RESULTS
print("\nCHRONOLOGICAL DATASET SPLITTING")
print("=" * 55)

for name, data in [
    ("Training", train_data),
    ("Validation", validation_data),
    ("Testing", test_data)
]:
    print(f"\n{name} dataset")
    print("-" * 35)
    print("Observations:", len(data))

    if not data.empty:
        print("First target time:", data["target_time"].min())
        print("Last target time:", data["target_time"].max())

# 7. VERIFY TOTAL OBSERVATIONS
total_split = (
    len(train_data) +
    len(validation_data) +
    len(test_data)
)

print("\nSPLIT VERIFICATION")
print("-" * 35)
print("Original observations:", len(df))
print("Total split observations:", total_split)
print("Observations accounted for:", total_split == len(df))

print("\nSaved files:")
print("Training:", train_path.exists())
print("Validation:", validation_path.exists())
print("Testing:", test_path.exists())
