
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from statsmodels.tsa.seasonal import seasonal_decompose

# 1. PROJECT DIRECTORIES
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "raw"
    / "london_hourly_temperature.csv"
)

FIGURE_DIR = BASE_DIR / "outputs" / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# 2. LOAD HOURLY DATA
df = pd.read_csv(DATA_PATH)

df["time"] = pd.to_datetime(df["time"], utc=True)
df["temperature_2m"] = pd.to_numeric(
    df["temperature_2m"], errors="coerce"
)

df = df.dropna(subset=["time", "temperature_2m"])
df = df.sort_values("time")

# 3. CONVERT HOURLY DATA TO DAILY AVERAGES
daily_temperature = (
    df.set_index("time")["temperature_2m"]
    .resample("D")
    .mean()
)

# 4. PERFORM TIME-SERIES DECOMPOSITION
decomposition = seasonal_decompose(
    daily_temperature,
    model="additive",
    period=365,
    extrapolate_trend="freq"
)

# 5. PLOT DECOMPOSITION COMPONENTS
fig = decomposition.plot()

fig.set_size_inches(15, 10)
fig.suptitle(
    "Time-Series Decomposition of London's Daily Temperature (2020-2025)",
    fontsize=14,
    y=1.02
)

plt.tight_layout()

figure_path = (
    FIGURE_DIR / "04_temperature_decomposition.png"
)

plt.savefig(figure_path, dpi=300, bbox_inches="tight")
plt.show()

# 6. COMPLETION CHECK
print("\nTIME-SERIES DECOMPOSITION COMPLETED")
print("=" * 50)

print("Daily observations:", len(daily_temperature))
print("Seasonal period:", 365, "days")
print("Decomposition chart saved:", figure_path)
print("Chart exists:", figure_path.exists())
