
"""
01_download_data.py

Download hourly historical temperature data for London, UK,
from the Open-Meteo Historical Weather API.

Period: 1 January 2020 – 31 December 2025
Variable: 2-metre air temperature (temperature_2m)
Timezone: GMT
"""

from pathlib import Path
import json
import requests
import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = BASE_DIR / "data" / "raw"
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = RAW_DATA_DIR / "london_temperature_hourly.csv"
METADATA_FILE = RAW_DATA_DIR / "download_metadata.json"


# --------------------------------------------------
# 2. LOCATION AND DOWNLOAD SETTINGS
# --------------------------------------------------

LOCATION = {
    "name": "London",
    "latitude": 51.5074,
    "longitude": -0.1278
}

START_DATE = "2020-01-01"
END_DATE = "2025-12-31"

API_URL = "https://archive-api.open-meteo.com/v1/archive"

PARAMETERS = {
    "latitude": LOCATION["latitude"],
    "longitude": LOCATION["longitude"],
    "start_date": START_DATE,
    "end_date": END_DATE,
    "hourly": "temperature_2m",
    "timezone": "GMT"
}


# --------------------------------------------------
# 3. DOWNLOAD DATA
# --------------------------------------------------

def download_weather_data():

    print("=" * 60)
    print("UK TEMPERATURE FORECASTING PROJECT")
    print("Downloading historical London temperature data")
    print("=" * 60)

    try:
        response = requests.get(
            API_URL,
            params=PARAMETERS,
            timeout=120
        )

        response.raise_for_status()

        data = response.json()

        if "hourly" not in data:
            raise ValueError(
                "The API response does not contain hourly data."
            )

        hourly_data = data["hourly"]

        if not hourly_data.get("time"):
            raise ValueError("No hourly observations were returned.")

        # Create the dataset
        df = pd.DataFrame({
            "datetime": hourly_data["time"],
            "temperature_2m": hourly_data["temperature_2m"]
        })

        # Convert datetime column
        df["datetime"] = pd.to_datetime(
            df["datetime"],
            errors="coerce"
        )

        # Convert temperature to numeric
        df["temperature_2m"] = pd.to_numeric(
            df["temperature_2m"],
            errors="coerce"
        )

        # Remove invalid timestamps
        df = df.dropna(subset=["datetime"])

        # Sort observations chronologically
        df = df.sort_values("datetime")

        # Remove duplicate timestamps
        df = df.drop_duplicates(
            subset=["datetime"],
            keep="first"
        )

        # Reset index
        df = df.reset_index(drop=True)

        # Save CSV file
        df.to_csv(OUTPUT_FILE, index=False)

        # Download metadata
        metadata = {
            "project": "UK Temperature Forecasting",
            "location": LOCATION["name"],
            "latitude": LOCATION["latitude"],
            "longitude": LOCATION["longitude"],
            "start_date": START_DATE,
            "end_date": END_DATE,
            "timezone": "GMT",
            "weather_variable": "temperature_2m",
            "source": "Open-Meteo Historical Weather API",
            "api_url": API_URL,
            "total_observations": len(df),
            "missing_temperature_values": int(
                df["temperature_2m"].isna().sum()
            ),
            "download_status": "successful"
        }

        with open(METADATA_FILE, "w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=4)

        # Display results
        print("\nDOWNLOAD COMPLETED SUCCESSFULLY")
        print("-" * 60)
        print(f"Location: {LOCATION['name']}")
        print(f"Period: {START_DATE} to {END_DATE}")
        print(f"Timezone: GMT")
        print(f"Total observations: {len(df)}")
        print(
            "Missing temperature values:",
            df["temperature_2m"].isna().sum()
        )
        print(f"\nDataset saved to: {OUTPUT_FILE}")
        print(f"Metadata saved to: {METADATA_FILE}")

        print("\nFirst five observations:")
        print(df.head())

        print("\nLast five observations:")
        print(df.tail())

        return df

    except requests.exceptions.RequestException as error:
        print(f"\nAPI DOWNLOAD ERROR: {error}")
        raise

    except (ValueError, KeyError) as error:
        print(f"\nDATA PROCESSING ERROR: {error}")
        raise


# --------------------------------------------------
# 4. MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":
    download_weather_data()
