"""Downloads real 2021-22 rainfall, temperature and humidity for every Karnataka district
from Open-Meteo (free, no key needed).

Run:  python get_weather.py        (needs internet, takes about 1 minute)
Creates: weather_2021_22.csv  -> the website then shows Rainfall, Temperature and Humidity fields.
"""
import time
import pandas as pd
import requests

DISTRICTS = {
 "Bagalkote": (16.18, 75.70), "Bengaluru Urban": (12.97, 77.59), "Bengaluru Rural": (13.25, 77.71),
 "Belagavi": (15.85, 74.50), "Ballari": (15.14, 76.92), "Bidar": (17.91, 77.52), "Vijayapura": (16.83, 75.71),
 "Chamarajanagar": (11.92, 76.94), "Chikkaballapur": (13.43, 77.73), "Chikmagalur": (13.32, 75.77),
 "Chitradurga": (14.23, 76.40), "Dakshina Kannada": (12.91, 74.86), "Davanagere": (14.47, 75.92),
 "Dharwad": (15.46, 75.01), "Gadag": (15.43, 75.63), "Kalaburagi": (17.33, 76.83), "Hassan": (13.00, 76.10),
 "Haveri": (14.79, 75.40), "Kodagu": (12.42, 75.74), "Kolar": (13.14, 78.13), "Koppal": (15.35, 76.15),
 "Mandya": (12.52, 76.90), "Mysuru": (12.30, 76.64), "Raichur": (16.21, 77.36), "Ramanagara": (12.72, 77.28),
 "Shivamogga": (13.93, 75.57), "Tumakuru": (13.34, 77.10), "Udupi": (13.34, 74.74),
 "Uttara Kannada": (14.81, 74.13), "Yadgir": (16.77, 77.14),
}
# crop year 2021-22: (first day, last day) of each season
SEASONS = {
 "Kharif": ("2021-06-01", "2021-10-31"),
 "Rabi":   ("2021-11-01", "2022-02-28"),
 "Summer": ("2022-03-01", "2022-05-31"),
}
URL = ("https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
       "&start_date=2021-06-01&end_date=2022-05-31"
       "&daily=temperature_2m_mean,precipitation_sum&hourly=relative_humidity_2m&timezone=Asia%2FKolkata")


def fetch(lat, lon):
    for attempt in range(4):
        try:
            r = requests.get(URL.format(lat=lat, lon=lon), timeout=60)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            print("   retry", attempt + 1, "->", e)
            time.sleep(5)
    raise SystemExit("Could not download weather. Check internet (try mobile hotspot) and run again.")


def season_table(name, data):
    d = pd.DataFrame(data["daily"])
    d["time"] = pd.to_datetime(d["time"])
    h = pd.DataFrame(data["hourly"])
    h["time"] = pd.to_datetime(h["time"])
    rows = []
    for season, (start, end) in SEASONS.items():
        part = d[(d["time"] >= start) & (d["time"] <= end)]
        hum = h[(h["time"] >= start) & (h["time"] < pd.Timestamp(end) + pd.Timedelta(days=1))]
        rows.append({"District": name, "Season": season,
                     "Rain_mm": round(part["precipitation_sum"].sum(), 1),   # total rain in the season
                     "Temp_C": round(part["temperature_2m_mean"].mean(), 2),  # average temperature
                     "Humidity_%": round(hum["relative_humidity_2m"].mean(), 1)})  # average humidity
    return rows


if __name__ == "__main__":
    rows = []
    for name, (lat, lon) in DISTRICTS.items():
        print("Downloading", name, "...")
        rows += season_table(name, fetch(lat, lon))
        time.sleep(1)
    out = pd.DataFrame(rows)
    out.to_csv("weather_2021_22.csv", index=False)
    print(out.head(6).to_string(index=False))
    print("Done. Created weather_2021_22.csv with", len(out), "rows")
