"""Global configuration for the Phase 2 pipeline.

All paths, constants, coordinates, model hyperparameters and small helpers
live here so that every experiment uses identical settings (SEED = 42).
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

SEED = 42


def set_global_seed(seed: int = SEED) -> None:
    """Seed python, numpy and (if installed) torch for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.set_num_threads(4)
    except ImportError:  # torch is optional for most modules
        pass


set_global_seed(SEED)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent          # phase2/
HANDOFF_DIR = BASE_DIR.parent                               # contains phase1/
PHASE1_DIR = HANDOFF_DIR / "phase1"
RAW_DIR = BASE_DIR / "data" / "raw"
EXTERNAL_DIR = BASE_DIR / "data" / "external"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FIGURES_DIR = BASE_DIR / "results" / "figures"
TABLES_DIR = BASE_DIR / "results" / "tables"
PAPER_DIR = BASE_DIR / "paper"
PAPER_FIG_DIR = PAPER_DIR / "figures"
PAPER_TAB_DIR = PAPER_DIR / "tables"

for _d in (RAW_DIR, EXTERNAL_DIR, PROCESSED_DIR, FIGURES_DIR, TABLES_DIR,
           PAPER_FIG_DIR, PAPER_TAB_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Folders searched (in order) for the raw WAQI annual CSV files.
RAW_SEARCH_DIRS = [
    RAW_DIR,
    PHASE1_DIR / "data" / "raw",
    HANDOFF_DIR.parent / "PHASE 1" / "ml-pm25-south-africa-phase1" / "data" / "raw",
]
RAW_FILE_TEMPLATE = "waqi-covid19-airqualitydata-{year}.csv"
CORE_YEARS = [2019, 2020, 2021, 2022]          # Phase 1 period (model development)
LONGITUDINAL_YEARS = [2023, 2024, 2025]        # post-COVID test years
HOLDOUT_2026_YEAR = 2026                       # optional ex-post check of the 2026 forecast
STUDY_START = "2019-01-01"
STUDY_END = "2025-12-31"
FORECAST_2026_START = "2026-01-01"
FORECAST_2026_END = "2026-12-31"

# ---------------------------------------------------------------------------
# Cities (coordinates identical to Phase 1 for comparability)
# ---------------------------------------------------------------------------
CITY_COORDS = {
    "Bloemfontein": (-29.0852, 26.1596),
    "Cape Town": (-33.9249, 18.4241),
    "Durban": (-29.8587, 31.0218),
    "East London": (-33.0153, 27.9116),
    "Johannesburg": (-26.2044, 28.0416),
    "Klerksdorp": (-26.8521, 26.6667),
    "Middelburg": (-25.7751, 29.4648),
    "Port Elizabeth": (-33.9608, 25.6022),
    "Pretoria": (-25.7479, 28.2293),
    "Richards Bay": (-28.7830, 32.0377),
    "Vereeniging": (-26.6731, 27.9261),
    "Worcester": (-33.6465, 19.4485),
}
MONITORED_CITIES = sorted(CITY_COORDS)

UNMONITORED_CITIES = {
    "Kimberley": (-28.7282, 24.7499),
    "Kuruman": (-27.4524, 23.4327),
    "Lebowakgomo": (-24.2, 29.5),
    "Mahikeng": (-25.8560, 25.6403),
    "Upington": (-28.4478, 21.2561),
    "Vryburg": (-26.9550, 24.7280),
}
ALL_CITY_COORDS = {**CITY_COORDS, **UNMONITORED_CITIES}

# Approximate South African coastline polyline (lat, lon), Alexander Bay to
# Kosi Bay, used only to compute an approximate distance-to-coast feature.
# Vertices are well-known coastal towns/capes (accuracy of order 10 km).
COASTLINE_VERTICES = [
    (-28.60, 16.48), (-29.25, 16.87), (-30.32, 17.27), (-31.80, 18.24),
    (-32.09, 18.31), (-32.75, 18.03), (-33.03, 17.93), (-33.90, 18.43),
    (-34.36, 18.47), (-34.42, 19.23), (-34.83, 20.00), (-34.40, 20.85),
    (-34.18, 22.14), (-34.08, 23.05), (-34.05, 23.37), (-34.05, 24.92),
    (-33.97, 25.63), (-33.60, 26.89), (-33.03, 27.92), (-31.63, 29.55),
    (-30.74, 30.45), (-29.87, 31.05), (-29.53, 31.22), (-28.80, 32.10),
    (-28.38, 32.42), (-26.90, 32.88),
]

# Region definitions are data driven (see features_multimodal.region_of):
HIGHVELD_MIN_ELEV_M = 1000.0   # interior plateau
COASTAL_MAX_DIST_KM = 50.0

# ---------------------------------------------------------------------------
# External data APIs (no key required)
# ---------------------------------------------------------------------------
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"
NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
ERA5_START = "2019-01-01"
OPEN_METEO_DAILY_VARS = [
    "temperature_2m_mean", "temperature_2m_max", "temperature_2m_min",
    "relative_humidity_2m_mean", "dew_point_2m_mean", "surface_pressure_mean",
    "wind_speed_10m_mean", "wind_speed_10m_max", "wind_direction_10m_dominant",
    "precipitation_sum", "shortwave_radiation_sum",
]
OPEN_METEO_HOURLY_VARS = ["boundary_layer_height"]
WEATHER_RENAME = {
    "temperature_2m_mean": "temp_mean",
    "temperature_2m_max": "temp_max",
    "temperature_2m_min": "temp_min",
    "relative_humidity_2m_mean": "humidity_mean",
    "dew_point_2m_mean": "dewpoint_mean",
    "surface_pressure_mean": "surface_pressure",
    "wind_speed_10m_mean": "wind_speed_mean",
    "wind_speed_10m_max": "wind_speed_max",
    "wind_direction_10m_dominant": "wind_direction",
    "precipitation_sum": "precipitation",
    "shortwave_radiation_sum": "shortwave_radiation",
}
WEATHER_VARS = list(WEATHER_RENAME.values()) + [
    "blh_mean", "blh_min", "diurnal_temp_range", "dewpoint_depression",
    "wind_u", "wind_v", "ventilation_index",
]

# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
OUTLIER_THRESHOLD = 500.0      # US EPA AQI scale tops out at 500
FFILL_MAX_DAYS = 3             # causal forward-fill limit
CO_POLLUTANTS = ["pm10", "no2", "so2", "o3", "co"]

# AQI classes (identical thresholds to Phase 1, on WAQI AQI units)
AQI_BINS = [-np.inf, 51.0, 101.0, 151.0, 201.0, 301.0, np.inf]
AQI_LABELS = ["Good", "Moderate", "USG", "Unhealthy", "Very Unhealthy", "Hazardous"]
RISK4_LABELS = ["Good", "Moderate", "USG", "Unhealthy+"]
ALERT_THRESHOLD = 100.0

# ---------------------------------------------------------------------------
# Models (fixed a priori; never tuned on any test period)
# ---------------------------------------------------------------------------
INNER_VAL_DAYS = 180           # last days of each training window used for early stopping
CATBOOST_PARAMS = dict(iterations=2000, learning_rate=0.05, depth=6,
                       loss_function="RMSE", random_seed=SEED, verbose=False,
                       thread_count=4, allow_writing_files=False)
XGB_PARAMS = dict(n_estimators=2000, learning_rate=0.03, max_depth=6,
                  subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                  objective="reg:squarederror", random_state=SEED, n_jobs=4,
                  tree_method="hist")
LGBM_PARAMS = dict(n_estimators=2000, learning_rate=0.03, num_leaves=31,
                   min_child_samples=20, subsample=0.8, subsample_freq=1,
                   colsample_bytree=0.8, random_state=SEED, n_jobs=4, verbose=-1,
                   deterministic=True, force_row_wise=True)
RF_PARAMS = dict(n_estimators=300, min_samples_leaf=3, max_features=0.5,
                 random_state=SEED, n_jobs=4)
RIDGE_ALPHA = 1.0
EARLY_STOPPING_ROUNDS = 100

# Phase 1 settings, reproduced only for the leakage audit (Table 2)
PHASE1_CATBOOST_PARAMS = dict(iterations=1000, loss_function="RMSE",
                              random_seed=SEED, verbose=False,
                              allow_writing_files=False, thread_count=4)
PHASE1_XGB_PARAMS = dict(booster="gbtree", base_score=0.5, n_estimators=1000,
                         max_depth=3, learning_rate=0.01,
                         objective="reg:squarederror", random_state=SEED,
                         n_jobs=4)

# Longitudinal adaptation
RECENCY_LAMBDAS = [0.0, 0.25, 0.5, 1.0, 2.0]   # per-year exponential decay candidates
CONFORMAL_ALPHA = 0.20                          # 80% prediction intervals
CONFORMAL_WINDOW_DAYS = 180
HORIZONS = [1, 3, 7, 14, 30]
N_BOOTSTRAP = 1000
BOOTSTRAP_BLOCK_DAYS = 7

# ST-GNN
STGNN_PARAMS = dict(window=14, hidden=32, gnn_layers=2, epochs=60, lr=1e-3,
                    weight_decay=1e-4, batch_days=32, patience=8,
                    train_mask_prob=0.25, dropout=0.1)

# ---------------------------------------------------------------------------
# Figure constants (IEEE)
# ---------------------------------------------------------------------------
IEEE_SINGLE_COL_IN = 3.5
IEEE_DOUBLE_COL_IN = 7.16
FIG_DPI = 300
REGION_COLORS = {"Highveld": "#b2182b", "Coastal": "#2166ac", "Inland lowland": "#4d9221"}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


def escape_latex(s) -> str:
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                 ("_", r"\_"), ("#", r"\#"), ("$", r"\$"), ("<", r"$<$"), (">", r"$>$")):
        s = s.replace(a, b)
    return s


def save_table(df, name: str, align: str | None = None, float_fmt: str = "{:.3f}") -> None:
    """Save a results table both as CSV (full precision) and as a LaTeX tabular.

    The .tex version formats floats with ``float_fmt``; the CSV keeps the
    same formatted strings so that the paper and the CSV agree exactly.
    """
    import pandas as pd  # local import keeps config light

    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda v: "--" if pd.isna(v) else float_fmt.format(v))
    out.to_csv(TABLES_DIR / f"{name}.csv", index=False)
    cols = list(out.columns)
    if align is None:
        align = "l" + "r" * (len(cols) - 1)
    lines = [r"\begin{tabular}{" + align + "}", r"\toprule",
             " & ".join(escape_latex(c) for c in cols) + r" \\", r"\midrule"]
    for _, row in out.iterrows():
        lines.append(" & ".join(escape_latex(v) for v in row.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    text = "\n".join(lines) + "\n"
    (TABLES_DIR / f"{name}.tex").write_text(text, encoding="utf-8")
    (PAPER_TAB_DIR / f"{name}.tex").write_text(text, encoding="utf-8")


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))
