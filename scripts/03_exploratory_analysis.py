
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==================================================
# 1. PROJECT DIRECTORIES
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "london_hourly_temperature.csv"
FIGURE_DIR = BASE_DIR / "outputs" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# ==================================================
# 2. LOAD DATA
# ==================================================

df = pd.read_csv(DATA_PATH)

df["time"] = pd.to_datetime(df["time"], utc=True)
df["temperature_2m"] = pd.to_numeric(
    df["temperature_2m"], errors="coerce"
)

df = df.dropna(subset=["time", "temperature_2m"])
df = df.sort_values("time").reset_index(drop=True)

print("EXPLORATORY DATA ANALYSIS")
print("=" * 50)
print("Total observations:", len(df))
print("First observation:", df["time"].min())
print("Last observation:", df["time"].max())

# ==================================================
# 3. DAILY TEMPERATURE TREND
# ==================================================

daily_temperature = (
    df.set_index("time")["temperature_2m"]
    .resample("D")
    .mean()
)

plt.figure(figsize=(15, 6))
plt.plot(daily_temperature.index, daily_temperature.values,
         linewidth=0.8)

plt.title("Daily Average Air Temperature in London (2020-2025)")
plt.xlabel("Year")
plt.ylabel("Temperature (°C)")
plt.grid(alpha=0.3)
plt.tight_layout()

daily_path = FIGURE_DIR / "01_temperature_trend.png"
plt.savefig(daily_path, dpi=300, bbox_inches="tight")

print("\nDaily chart saved:", daily_path)
plt.show()

# ==================================================
# 4. MONTHLY AVERAGE TEMPERATURE
# ==================================================

df["month"] = df["time"].dt.month

monthly_average = (
    df.groupby("month")["temperature_2m"]
    .mean()
    .reindex(range(1, 13))
)

month_names = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
]

plt.figure(figsize=(12, 6))
plt.bar(month_names, monthly_average.values)

plt.title("Average Monthly Air Temperature in London (2020-2025)")
plt.xlabel("Month")
plt.ylabel("Temperature (°C)")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

monthly_path = FIGURE_DIR / "02_monthly_average_temperature.png"
plt.savefig(monthly_path, dpi=300, bbox_inches="tight")

print("\nMONTHLY AVERAGE TEMPERATURES")
for month, value in zip(month_names, monthly_average.values):
    print(f"{month}: {value:.2f} °C")

print("Monthly chart saved:", monthly_path)
plt.show()

# ==================================================
# 5. HOURLY AVERAGE TEMPERATURE
# ==================================================

df["hour"] = df["time"].dt.hour

hourly_average = (
    df.groupby("hour")["temperature_2m"]
    .mean()
    .reindex(range(24))
)

plt.figure(figsize=(13, 6))
plt.plot(
    hourly_average.index,
    hourly_average.values,
    marker="o",
    linewidth=2
)

plt.title("Average Hourly Air Temperature in London (2020-2025)")
plt.xlabel("Hour of the Day (UTC)")
plt.ylabel("Temperature (°C)")
plt.xticks(range(24))
plt.grid(alpha=0.3)
plt.tight_layout()

hourly_path = FIGURE_DIR / "03_hourly_average_temperature.png"
plt.savefig(hourly_path, dpi=300, bbox_inches="tight")

print("\nHOURLY AVERAGE TEMPERATURES")
for hour, value in hourly_average.items():
    print(f"{hour:02d}:00 UTC: {value:.2f} °C")

print("Hourly chart saved:", hourly_path)
plt.show()

# ==================================================
# 6. FINAL COMPLETION CHECK
# ==================================================

print("\n" + "=" * 50)
print("EXPLORATORY ANALYSIS COMPLETED")
print("=" * 50)

print("Daily chart:", daily_path.exists())
print("Monthly chart:", monthly_path.exists())
print("Hourly chart:", hourly_path.exists())
