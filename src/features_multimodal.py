"""Leak-free multimodal feature construction.

Feature groups (all PM2.5-derived features are shifted by at least one day):
  F1  Phase 1 calendar features + annual lags (364, 728, 1092 days)
  F2  cyclical encodings + short lags (1,2,3,7,14) + rolling stats + EMA
  F3  ERA5 meteorology of day t (perfect-prognosis assumption, see paper),
      1-day weather lags, 3-day rolling wind/precipitation, elevation
  F4  static geography + inverse-distance-weighted (IDW) PM2.5 of OTHER
      stations at t-1 (j != i, j in the training station pool)
  F5  lagged co-pollutants (pm10, no2, so2, o3, co) at t-1
A lagged-weather-only variant of F3 (F3lag) quantifies the optimism of
using same-day reanalysis weather.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import (ALL_CITY_COORDS, CO_POLLUTANTS, COASTAL_MAX_DIST_KM,
                    EXTERNAL_DIR, HIGHVELD_MIN_ELEV_M, MONITORED_CITIES,
                    PROCESSED_DIR, haversine_km)

CAL_FEATS = ["dayofweek", "quarter", "month", "year", "dayofyear", "dayofmonth", "weekofyear"]
ANNUAL_LAGS = [364, 728, 1092]
SHORT_LAGS = [1, 2, 3, 7, 14]
WEATHER_NOW = ["temp_mean", "temp_max", "temp_min", "humidity_mean", "dewpoint_mean",
               "surface_pressure", "wind_speed_mean", "wind_speed_max", "wind_direction",
               "precipitation", "shortwave_radiation", "blh_mean", "blh_min",
               "diurnal_temp_range", "dewpoint_depression", "wind_u", "wind_v",
               "ventilation_index"]
WEATHER_LAGGED = ["temp_mean", "humidity_mean", "wind_speed_mean", "precipitation",
                  "blh_mean", "surface_pressure", "ventilation_index", "diurnal_temp_range"]

F1 = CAL_FEATS + [f"lag{k}" for k in ANNUAL_LAGS]
F2 = ["doy_sin", "doy_cos", "dow_sin", "dow_cos"] + [f"pm_lag{k}" for k in SHORT_LAGS] + \
     ["roll7_mean", "roll7_std", "roll30_mean", "ema7"]
F3 = WEATHER_NOW + [f"{v}_lag1" for v in WEATHER_LAGGED] + ["wind3_mean", "precip3_sum", "elevation_m"]
F3LAG = [f"{v}_lag1" for v in WEATHER_LAGGED] + ["elevation_m"]
F4 = ["Lat", "Long", "elevation_m", "dist_to_coast_km", "idw_pm25_lag1", "idw_pm25_roll7"]
F5 = [f"{p}_lag1" for p in CO_POLLUTANTS]

FEATURE_SETS = {
    "F1": F1,
    "F1+F2": F1 + F2,
    "F1+F2+F3lag": F1 + F2 + F3LAG,
    "F1+F2+F3": F1 + F2 + F3,
    "F1+F2+F3+F4": F1 + F2 + F3 + F4,
    "F1+F2+F3+F4+F5": F1 + F2 + F3 + F4 + F5,
}
# Spatial (no own-city PM2.5 history at all): used for LOCO / unmonitored cities
SPATIAL_COORDS = CAL_FEATS + ["Lat", "Long"]                       # Phase 1 approach
SPATIAL_F3 = CAL_FEATS + ["doy_sin", "doy_cos", "dow_sin", "dow_cos"] + F3 + ["Lat", "Long"]
SPATIAL_F3F4 = CAL_FEATS + ["doy_sin", "doy_cos", "dow_sin", "dow_cos"] + F3 + F4
SPATIAL_F3F4_NOXY = [c for c in SPATIAL_F3F4 if c not in ("Lat", "Long")]
SPATIAL_SETS = {"Coords (Phase 1)": SPATIAL_COORDS, "F3 weather": SPATIAL_F3,
                "F3+F4 weather+IDW": SPATIAL_F3F4, "F3+F4 no coordinates": SPATIAL_F3F4_NOXY}


def dedup(cols):
    seen, out = set(), []
    for c in cols:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


for _k in list(FEATURE_SETS):
    FEATURE_SETS[_k] = dedup(FEATURE_SETS[_k])
for _k in list(SPATIAL_SETS):
    SPATIAL_SETS[_k] = dedup(SPATIAL_SETS[_k])


# ---------------------------------------------------------------------------
def load_panel() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / "za_pm25_2019_2025.csv")


def load_weather() -> pd.DataFrame:
    return pd.read_csv(EXTERNAL_DIR / "era5_daily_weather.csv")


def load_meta() -> pd.DataFrame:
    meta = pd.read_csv(EXTERNAL_DIR / "city_metadata.csv")
    meta["region"] = meta.apply(region_of, axis=1)
    return meta


def region_of(row) -> str:
    if row["dist_to_coast_km"] <= COASTAL_MAX_DIST_KM:
        return "Coastal"
    if row["elevation_m"] >= HIGHVELD_MIN_ELEV_M:
        return "Highveld"
    return "Inland lowland"


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    dt = pd.to_datetime(df["Date"])
    df["dayofweek"] = dt.dt.dayofweek
    df["quarter"] = dt.dt.quarter
    df["month"] = dt.dt.month
    df["year"] = dt.dt.year
    df["dayofyear"] = dt.dt.dayofyear
    df["dayofmonth"] = dt.dt.day
    df["weekofyear"] = dt.dt.isocalendar().week.astype(int).values
    df["doy_sin"] = np.sin(2 * np.pi * df["dayofyear"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["dayofyear"] / 365.25)
    df["dow_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7)
    return df


def add_pm_history(df: pd.DataFrame, col: str = "pm25_filled") -> pd.DataFrame:
    """Own-city lags and rolling statistics, strictly shifted by >= 1 day."""
    df = df.sort_values(["City", "Date"]).copy()
    g = df.groupby("City", sort=False)[col]
    for k in ANNUAL_LAGS:
        df[f"lag{k}"] = g.shift(k)
    for k in SHORT_LAGS:
        df[f"pm_lag{k}"] = g.shift(k)
    s1 = g.shift(1)
    grp = s1.groupby(df["City"], sort=False)
    df["roll7_mean"] = grp.transform(lambda s: s.rolling(7, min_periods=3).mean())
    df["roll7_std"] = grp.transform(lambda s: s.rolling(7, min_periods=3).std())
    df["roll30_mean"] = grp.transform(lambda s: s.rolling(30, min_periods=10).mean())
    df["ema7"] = grp.transform(lambda s: s.ewm(span=7, adjust=False, ignore_na=True).mean())
    return df


def weather_features(weather: pd.DataFrame) -> pd.DataFrame:
    w = weather.sort_values(["City", "Date"]).copy()
    g = w.groupby("City", sort=False)
    for v in WEATHER_LAGGED:
        w[f"{v}_lag1"] = g[v].shift(1)
    w["wind3_mean"] = g["wind_speed_mean"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    w["precip3_sum"] = g["precipitation"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    return w


def idw_features(panel: pd.DataFrame, targets: pd.DataFrame, pool: list[str],
                 power: float = 2.0) -> pd.DataFrame:
    """IDW of other stations' observed PM2.5 at t-1 (and 7-day mean to t-1).

    ``targets`` has columns City, Date. For a target city i, only stations in
    ``pool`` with j != i contribute, so a held-out or unmonitored city never
    sees its own values. Imputed values are never used (observed only).
    """
    all_dates = pd.date_range(min(panel["Date"].min(), targets["Date"].min()),
                              max(panel["Date"].max(), targets["Date"].max()), freq="D")
    obs = panel[panel["is_imputed"] == 0] if "is_imputed" in panel else panel
    Y = (obs.pivot_table(index="Date", columns="City", values="pm25_obs_w")
            .reindex(index=all_dates.strftime("%Y-%m-%d"), columns=pool))
    L1 = Y.shift(1)
    R7 = Y.rolling(7, min_periods=3).mean().shift(1)
    out = []
    for city, tg in targets.groupby("City"):
        lat, lon = ALL_CITY_COORDS[city]
        others = [j for j in pool if j != city]
        d = np.array([haversine_km(lat, lon, *ALL_CITY_COORDS[j]) for j in others])
        w = 1.0 / np.maximum(d, 1.0) ** power
        res = {}
        for name, M in (("idw_pm25_lag1", L1), ("idw_pm25_roll7", R7)):
            m = M[others]
            num = m.fillna(0.0).values @ w
            den = m.notna().values @ w
            vals = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
            res[name] = pd.Series(vals, index=m.index)
        frame = pd.DataFrame(res).reindex(tg["Date"].values)
        frame["City"] = city
        frame["Date"] = tg["Date"].values
        out.append(frame.reset_index(drop=True))
    return pd.concat(out, ignore_index=True)


def add_copollutants(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["City", "Date"]).copy()
    for p in CO_POLLUTANTS:
        if p in df:
            df[f"{p}_lag1"] = df.groupby("City", sort=False)[p].shift(1)
        else:
            df[f"{p}_lag1"] = np.nan
    return df


def build_monitored_frame(panel: pd.DataFrame | None = None, weather: pd.DataFrame | None = None,
                          meta: pd.DataFrame | None = None, pool: list[str] | None = None) -> pd.DataFrame:
    """All features for the 12 monitored cities on every panel date."""
    panel = load_panel() if panel is None else panel
    weather = load_weather() if weather is None else weather
    meta = load_meta() if meta is None else meta
    pool = MONITORED_CITIES if pool is None else pool
    df = add_calendar(panel.copy())
    df = add_pm_history(df)
    df = add_copollutants(df)
    df = df.merge(weather_features(weather), on=["City", "Date"], how="left")
    df = df.merge(meta[["City", "Lat", "Long", "elevation_m", "dist_to_coast_km", "region"]],
                  on="City", how="left")
    idw = idw_features(panel, df[["City", "Date"]], pool)
    df = df.merge(idw, on=["City", "Date"], how="left")
    return df.sort_values(["City", "Date"]).reset_index(drop=True)


def build_target_frame(cities: list[str], dates: pd.DatetimeIndex, panel: pd.DataFrame,
                       weather: pd.DataFrame, meta: pd.DataFrame, pool: list[str]) -> pd.DataFrame:
    """Feature rows for cities without own PM2.5 history (unmonitored/LOCO)."""
    base = pd.DataFrame([(c, d) for c in cities for d in dates.strftime("%Y-%m-%d")],
                        columns=["City", "Date"])
    base = add_calendar(base)
    base = base.merge(weather_features(weather), on=["City", "Date"], how="left")
    base = base.merge(meta[["City", "Lat", "Long", "elevation_m", "dist_to_coast_km", "region"]],
                      on="City", how="left")
    idw = idw_features(panel, base[["City", "Date"]], pool)
    return base.merge(idw, on=["City", "Date"], how="left")


def weather_prior(weather: pd.DataFrame, years: list[int], target: pd.DataFrame,
                  cols: list[str]) -> pd.DataFrame:
    """Attach day-of-year climatological priors (from ``years`` only) for the
    weather columns ``cols``; the actual weather values are overwritten."""
    from fetch_meteorology import doy_climatology

    clim = doy_climatology(weather, years)
    wf = weather_features(weather)
    clim_feats = doy_climatology(wf.drop(columns=[c for c in wf.columns if c.endswith("_lag1")]), years)
    for c in cols:
        if c not in clim.columns and c in clim_feats.columns:
            clim[c] = clim_feats[c].values
    t = target.copy()
    dt = pd.to_datetime(t["Date"])
    doy = dt.dt.dayofyear
    t["_doy"] = np.where(dt.dt.is_leap_year & (dt.dt.month > 2), doy - 1, doy).clip(1, 365)
    t = t.drop(columns=[c for c in cols if c in t.columns])
    keep = ["City", "doy"] + [c for c in cols if c in clim.columns]
    t = t.merge(clim[keep].rename(columns={"doy": "_doy"}), on=["City", "_doy"], how="left")
    return t.drop(columns="_doy")


if __name__ == "__main__":
    f = build_monitored_frame()
    f.to_pickle(PROCESSED_DIR / "features_monitored.pkl")
    print(f.shape)
    for k, v in FEATURE_SETS.items():
        print(k, len(v))
