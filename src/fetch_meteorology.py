"""Download and cache ERA5 daily meteorology, elevation and coastal distance.

Source: Open-Meteo Historical Weather API (ERA5 reanalysis, no API key).
Dates are requested in GMT because WAQI daily values are UTC based.
Outputs (cached, re-used on later runs):
  data/external/era5_daily_weather.csv   one row per (City, Date)
  data/external/city_metadata.csv        coordinates, elevation, coast distance
  data/external/era5_doy_climatology_2019_2025.csv  day-of-year priors used
                                          for the prospective 2026 forecast
"""
from __future__ import annotations

import json
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

from config import (ALL_CITY_COORDS, COASTLINE_VERTICES, ERA5_START, EXTERNAL_DIR,
                    FORECAST_2026_END, OPEN_METEO_ARCHIVE_URL,
                    OPEN_METEO_DAILY_VARS, OPEN_METEO_ELEVATION_URL,
                    OPEN_METEO_HOURLY_VARS, UNMONITORED_CITIES, WEATHER_RENAME,
                    haversine_km)

WEATHER_CSV = EXTERNAL_DIR / "era5_daily_weather.csv"
META_CSV = EXTERNAL_DIR / "city_metadata.csv"
CLIM_CSV = EXTERNAL_DIR / "era5_doy_climatology_2019_2025.csv"
FETCH_LOG = EXTERNAL_DIR / "fetch_log.json"


def _get(url: str, params: dict, tries: int = 6) -> dict:
    for attempt in range(tries):
        r = requests.get(url, params=params, timeout=180)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429 or r.status_code >= 500:
            wait = 20 * (attempt + 1)
            print(f"    HTTP {r.status_code}; retrying in {wait}s")
            time.sleep(wait)
            continue
        raise RuntimeError(f"Request failed ({r.status_code}): {r.text[:300]}")
    raise RuntimeError("Open-Meteo request kept failing after retries")


def dist_to_coast_km(lat: float, lon: float) -> float:
    """Minimum great-circle distance to the coastline polyline (densified)."""
    pts = []
    for (a_lat, a_lon), (b_lat, b_lon) in zip(COASTLINE_VERTICES[:-1], COASTLINE_VERTICES[1:]):
        for f in np.linspace(0, 1, 50):
            pts.append((a_lat + f * (b_lat - a_lat), a_lon + f * (b_lon - a_lon)))
    pts = np.array(pts)
    return float(np.min(haversine_km(lat, lon, pts[:, 0], pts[:, 1])))


def fetch_city(city: str, lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    params = {
        "latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
        "daily": ",".join(OPEN_METEO_DAILY_VARS),
        "hourly": ",".join(OPEN_METEO_HOURLY_VARS),
        "timezone": "GMT", "wind_speed_unit": "ms", "models": "era5",
    }
    js = _get(OPEN_METEO_ARCHIVE_URL, params)
    daily = pd.DataFrame(js["daily"]).rename(columns={"time": "Date"})
    hourly = pd.DataFrame(js["hourly"])
    hourly["Date"] = hourly["time"].str.slice(0, 10)
    blh = hourly.groupby("Date")["boundary_layer_height"].agg(["mean", "min"])
    blh.columns = ["blh_mean", "blh_min"]
    daily = daily.merge(blh.reset_index(), on="Date", how="left")
    daily = daily.rename(columns=WEATHER_RENAME)
    daily.insert(0, "City", city)
    daily["grid_elevation_m"] = js.get("elevation", np.nan)
    return daily


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["diurnal_temp_range"] = df["temp_max"] - df["temp_min"]
    df["dewpoint_depression"] = df["temp_mean"] - df["dewpoint_mean"]
    rad = np.deg2rad(df["wind_direction"])
    # meteorological convention: direction the wind blows FROM
    df["wind_u"] = -df["wind_speed_mean"] * np.sin(rad)
    df["wind_v"] = -df["wind_speed_mean"] * np.cos(rad)
    # ventilation index = mixing height x transport wind (m^2/s)
    df["ventilation_index"] = df["blh_mean"] * df["wind_speed_mean"]
    return df


def doy_climatology(weather: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    """Day-of-year mean of each weather variable per city over ``years``.

    Feb 29 is mapped to day 59 (Feb 28) so the climatology has 365 days, and
    a centred 15-day circular smoothing is applied per city.
    """
    w = weather[pd.to_datetime(weather["Date"]).dt.year.isin(years)].copy()
    dt = pd.to_datetime(w["Date"])
    doy = dt.dt.dayofyear
    leap_shift = dt.dt.is_leap_year & (dt.dt.month > 2)
    w["doy"] = np.where(leap_shift, doy - 1, doy).clip(1, 365)
    num_cols = [c for c in w.columns if c not in ("City", "Date", "doy", "grid_elevation_m")
                and pd.api.types.is_numeric_dtype(w[c])]
    clim = w.groupby(["City", "doy"])[num_cols].mean().reset_index()
    out = []
    for city, g in clim.groupby("City"):
        g = g.set_index("doy")[num_cols].reindex(range(1, 366)).interpolate(limit_direction="both")
        sm = pd.concat([g.iloc[-7:], g, g.iloc[:7]])[num_cols].rolling(15, center=True).mean().iloc[7:-7]
        sm["City"] = city
        sm.index.name = "doy"
        out.append(sm.reset_index())
    return pd.concat(out, ignore_index=True)


def latest_available_end() -> str:
    # ERA5 on Open-Meteo lags real time by about 5 days; stay a week behind.
    end = min(date.today() - timedelta(days=7), date.fromisoformat(FORECAST_2026_END))
    return end.isoformat()


def fetch_all(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    end = latest_available_end()
    if WEATHER_CSV.exists() and META_CSV.exists() and not force:
        w = pd.read_csv(WEATHER_CSV)
        meta = pd.read_csv(META_CSV)
        if set(ALL_CITY_COORDS) <= set(w["City"]) and w["Date"].max() >= "2025-12-31":
            print(f"Using cached ERA5 weather ({len(w)} rows, {w['Date'].min()} to {w['Date'].max()})")
            if not CLIM_CSV.exists():
                doy_climatology(w, list(range(2019, 2026))).to_csv(CLIM_CSV, index=False)
            return w, meta

    frames, meta_rows = [], []
    for city, (lat, lon) in ALL_CITY_COORDS.items():
        print(f"  Fetching ERA5 {ERA5_START}..{end} for {city}")
        frames.append(fetch_city(city, lat, lon, ERA5_START, end))
        time.sleep(3)
    weather = engineer(pd.concat(frames, ignore_index=True))

    # Elevation from the Copernicus 90 m DEM via Open-Meteo (one batched call)
    lats = ",".join(str(v[0]) for v in ALL_CITY_COORDS.values())
    lons = ",".join(str(v[1]) for v in ALL_CITY_COORDS.values())
    elev = _get(OPEN_METEO_ELEVATION_URL, {"latitude": lats, "longitude": lons})["elevation"]
    for (city, (lat, lon)), z in zip(ALL_CITY_COORDS.items(), elev):
        meta_rows.append({
            "City": city, "Lat": lat, "Long": lon, "elevation_m": float(z),
            "dist_to_coast_km": dist_to_coast_km(lat, lon),
            "monitored": int(city not in UNMONITORED_CITIES),
        })
    meta = pd.DataFrame(meta_rows)
    weather = weather.drop(columns=["grid_elevation_m"])
    weather.to_csv(WEATHER_CSV, index=False)
    meta.to_csv(META_CSV, index=False)
    doy_climatology(weather, list(range(2019, 2026))).to_csv(CLIM_CSV, index=False)
    FETCH_LOG.write_text(json.dumps({
        "source": OPEN_METEO_ARCHIVE_URL, "model": "era5", "timezone": "GMT",
        "start": ERA5_START, "end": end, "fetched_on": date.today().isoformat(),
        "rows": int(len(weather)),
    }, indent=2))
    print(f"Saved {len(weather)} weather rows and metadata for {len(meta)} cities")
    return weather, meta


if __name__ == "__main__":
    fetch_all()
