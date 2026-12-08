"""Ingest raw WAQI files (2019-2025, optional 2026), build a causal daily panel.

Key differences from Phase 1 ``preprocess.py``:
  * ``is_imputed`` is tracked for every (City, Date).
  * Gaps are filled causally: forward fill for at most 3 days, otherwise the
    expanding city-month median of observations strictly before day t.
    (Phase 1 used the full-period city mean, which uses future values.)
  * Values above 500 (WAQI sentinel, e.g. Middelburg 999 on 2019-05-15/16)
    are flagged; features and the default training target are winsorized at
    500 while evaluation always uses the unclipped observed value.
  * Co-pollutants (pm10, no2, so2, o3, co) are retained.

Outputs (data/processed/):
  za_all_species_2019_2026.csv   ZA-only long table of every species
  za_pm25_2019_2025.csv          daily causal PM2.5 panel + co-pollutants
  za_pm25_2026_holdout.csv       2026 observations (only if the file exists)
  data_status.json               which raw files were found
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from config import (CO_POLLUTANTS, CORE_YEARS, FFILL_MAX_DAYS, HOLDOUT_2026_YEAR,
                    LONGITUDINAL_YEARS, MONITORED_CITIES, OUTLIER_THRESHOLD,
                    PHASE1_DIR, PROCESSED_DIR, RAW_FILE_TEMPLATE,
                    RAW_SEARCH_DIRS, STUDY_END, STUDY_START, TABLES_DIR)

PANEL_CSV = PROCESSED_DIR / "za_pm25_2019_2025.csv"
HOLDOUT_CSV = PROCESSED_DIR / "za_pm25_2026_holdout.csv"
SPECIES_CSV = PROCESSED_DIR / "za_all_species_2019_2026.csv"
STATUS_JSON = PROCESSED_DIR / "data_status.json"

# WAQI occasionally renames cities (Port Elizabeth became Gqeberha in 2021).
CITY_ALIASES = {"Gqeberha": "Port Elizabeth", "Nelson Mandela Bay": "Port Elizabeth",
                "eThekwini": "Durban", "Tshwane": "Pretoria"}


def find_raw_file(year: int):
    name = RAW_FILE_TEMPLATE.format(year=year)
    for d in RAW_SEARCH_DIRS:
        p = d / name
        if p.exists():
            return p
    return None


def read_za(path, year: int) -> pd.DataFrame:
    """Read one global WAQI CSV in chunks and keep South African rows."""
    cache = PROCESSED_DIR / f"za_raw_{year}.csv"
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        return pd.read_csv(cache)
    parts = []
    for chunk in pd.read_csv(path, comment="#", skipinitialspace=True,
                             low_memory=False, chunksize=500_000):
        chunk.columns = [c.strip() for c in chunk.columns]
        parts.append(chunk[chunk["Country"] == "ZA"])
    df = pd.concat(parts, ignore_index=True)
    df["file_year"] = year
    df.to_csv(cache, index=False)
    return df


def load_species() -> tuple[pd.DataFrame, dict]:
    status = {"files": {}, "source": "raw_waqi"}
    frames = []
    for year in CORE_YEARS + LONGITUDINAL_YEARS + [HOLDOUT_2026_YEAR]:
        p = find_raw_file(year)
        status["files"][str(year)] = str(p) if p else None
        if p is None:
            print(f"  [missing] {RAW_FILE_TEMPLATE.format(year=year)}")
            continue
        df = read_za(p, year)
        print(f"  {p.name}: {len(df):,} ZA rows")
        frames.append(df)
    if not frames:
        return pd.DataFrame(), status
    sp = pd.concat(frames, ignore_index=True)
    sp["City"] = sp["City"].replace(CITY_ALIASES)
    sp["Specie"] = sp["Specie"].str.strip().str.replace(" ", "-")
    sp["Date"] = pd.to_datetime(sp["Date"]).dt.strftime("%Y-%m-%d")
    sp["median"] = pd.to_numeric(sp["median"], errors="coerce")
    # A boundary date can appear in two annual files: prefer the file whose
    # year matches the date, then the first occurrence.
    sp["_pref"] = (sp["Date"].str.slice(0, 4).astype(int) != sp["file_year"]).astype(int)
    sp = (sp.sort_values(["_pref", "file_year"])
            .drop_duplicates(["Date", "City", "Specie"], keep="first")
            .drop(columns="_pref"))
    return sp, status


def fallback_from_phase1() -> pd.DataFrame:
    """Development fallback only: rebuild observed values from Phase 1's
    mean-imputed file (imputed rows carry the repeated non-integer city mean)."""
    df = pd.read_csv(PHASE1_DIR / "data" / "processed" / "pm25_clean.csv")
    rows = []
    for city, g in df.groupby("City"):
        v = g["Median_PM25"]
        nonint = v[(v % 1) != 0]
        fill_val = nonint.mode().iloc[0] if len(nonint) else np.nan
        obs = v.where(~np.isclose(v, fill_val))
        rows.append(pd.DataFrame({"Date": g["Date"], "City": city, "Specie": "pm25",
                                  "median": obs, "count": np.nan}))
    sp = pd.concat(rows).dropna(subset=["median"])
    return sp


def causal_fill(dates: pd.DatetimeIndex, y: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return (filled series, method) using only information up to day t."""
    filled = y.ffill(limit=FFILL_MAX_DAYS)
    method = pd.Series(np.where(y.notna(), "observed",
                                np.where(filled.notna(), "ffill", "")), index=y.index)
    need = filled.isna()
    if need.any():
        months = dates.month
        obs_mask = y.notna().values
        vals = y.values
        for i in np.where(need.values)[0]:
            prior = obs_mask[:i]
            same_m = prior & (months[:i] == months[i])
            if same_m.any():
                filled.iloc[i] = np.median(vals[:i][same_m])
                method.iloc[i] = "city_month_median"
            elif prior.any():
                filled.iloc[i] = np.median(vals[:i][prior])
                method.iloc[i] = "city_median"
    return filled, method


def build_panel(sp: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    dates = pd.date_range(start, end, freq="D")
    pm = sp[sp["Specie"] == "pm25"]
    out = []
    for city in MONITORED_CITIES:
        c = pm[(pm["City"] == city) & (pm["Date"] >= start) & (pm["Date"] <= end)]
        s = c.set_index(pd.to_datetime(c["Date"]))["median"].reindex(dates)
        cnt = c.set_index(pd.to_datetime(c["Date"]))["count"].reindex(dates) if "count" in c else np.nan
        frame = pd.DataFrame({"Date": dates, "City": city, "pm25_obs": s.values,
                              "pm25_count": np.asarray(cnt, dtype=float)})
        frame["is_outlier"] = (frame["pm25_obs"] > OUTLIER_THRESHOLD).astype(int)
        frame["pm25_obs_w"] = frame["pm25_obs"].clip(upper=OUTLIER_THRESHOLD)
        if s.notna().any():
            first, last = s.first_valid_index(), s.last_valid_index()
            frame["in_span"] = ((frame["Date"] >= first) & (frame["Date"] <= last)).astype(int)
        else:
            frame["in_span"] = 0
        filled, method = causal_fill(dates, frame["pm25_obs_w"])
        frame["pm25_filled"] = filled.where(frame["in_span"] == 1)
        frame["fill_method"] = method.where(frame["in_span"] == 1, "")
        frame["is_imputed"] = ((frame["in_span"] == 1) & frame["pm25_obs"].isna()).astype(int)
        for pol in CO_POLLUTANTS:
            cp = sp[(sp["Specie"] == pol) & (sp["City"] == city)]
            frame[pol] = (cp.set_index(pd.to_datetime(cp["Date"]))["median"]
                          .reindex(dates).values) if len(cp) else np.nan
        out.append(frame)
    panel = pd.concat(out, ignore_index=True)
    panel["Date"] = panel["Date"].dt.strftime("%Y-%m-%d")
    return panel


def year_summary(panel: pd.DataFrame, sp: pd.DataFrame) -> pd.DataFrame:
    p = panel.copy()
    p["Year"] = p["Date"].str.slice(0, 4).astype(int)
    rows = []
    for y, g in p.groupby("Year"):
        span = g[g["in_span"] == 1]
        obs = span[span["is_imputed"] == 0]
        active = sorted(obs["City"].unique())
        inactive = sorted(set(MONITORED_CITIES) - set(active))
        za_cities = sorted(sp.loc[(sp["Specie"] == "pm25") & (sp["Date"].str.slice(0, 4) == str(y)), "City"].unique()) if len(sp) else []
        extra = sorted(set(za_cities) - set(MONITORED_CITIES))
        rows.append({
            "Year": y, "Active cities": len(active),
            "Span rows": len(span), "Observed rows": len(obs),
            "Imputed %": 100.0 * (1 - len(obs) / max(len(span), 1)),
            "Mean PM2.5 (obs)": obs["pm25_obs"].mean(),
            "Median PM2.5 (obs)": obs["pm25_obs"].median(),
            "Outliers >500": int(span["is_outlier"].sum()),
            "Not reporting": ", ".join(inactive) if inactive else "none",
            "Other ZA cities in WAQI": ", ".join(extra) if extra else "none",
        })
    return pd.DataFrame(rows)


def preprocess() -> pd.DataFrame:
    print("=== Causal preprocessing (2019-2025) ===")
    sp, status = load_species()
    core_found = [status["files"][str(y)] is not None for y in CORE_YEARS]
    if not all(core_found):
        print("  WARNING: raw 2019-2022 WAQI files not found; using the Phase 1"
              " cleaned file as a DEVELOPMENT FALLBACK (no co-pollutants).")
        fb = fallback_from_phase1()
        sp = pd.concat([sp, fb], ignore_index=True) if len(sp) else fb
        status["source"] = "phase1_clean_fallback"
    sp.to_csv(SPECIES_CSV, index=False)
    status["years_with_raw"] = [int(y) for y, f in status["files"].items() if f]
    status["has_longitudinal"] = all(status["files"][str(y)] for y in LONGITUDINAL_YEARS)
    status["has_2026"] = status["files"][str(HOLDOUT_2026_YEAR)] is not None

    end = STUDY_END if status["has_longitudinal"] else "2022-12-31"
    panel = build_panel(sp, STUDY_START, end)
    panel.to_csv(PANEL_CSV, index=False)
    print(f"  Saved panel {PANEL_CSV.name}: {len(panel):,} rows, "
          f"{int((panel.in_span == 1).sum()):,} in span, "
          f"{int(((panel.in_span == 1) & (panel.is_imputed == 0)).sum()):,} observed")

    if status["has_2026"]:
        h = build_panel(sp, "2026-01-01", "2026-12-31")
        h = h[h["pm25_obs"].notna()][["Date", "City", "pm25_obs"]]
        h.to_csv(HOLDOUT_CSV, index=False)
        status["holdout_2026_last_date"] = h["Date"].max() if len(h) else None
        print(f"  Saved 2026 holdout observations: {len(h)} rows (to {status['holdout_2026_last_date']})")

    ys = year_summary(panel, sp)
    ys.to_csv(TABLES_DIR / "dataset_year_summary.csv", index=False)
    print(ys[["Year", "Active cities", "Observed rows", "Imputed %", "Not reporting"]].to_string(index=False))

    # Species inventory (ZA, all cities) for the co-pollutant study
    if len(sp):
        inv = (sp.assign(Year=sp["Date"].str.slice(0, 4))
                 .groupby(["Specie", "Year"]).size().unstack(fill_value=0))
        inv.to_csv(TABLES_DIR / "za_species_inventory.csv")
        status["za_rows_2019_2022"] = int(sp[sp["Date"] <= "2022-12-31"].shape[0])
    STATUS_JSON.write_text(json.dumps(status, indent=2))
    return panel


if __name__ == "__main__":
    preprocess()
