"""Multi-horizon direct forecasting with Conformalized Quantile Regression.

For an origin day t (everything observed up to the end of day t) and a
horizon h, the target is PM2.5(t+h). Inputs are:
  * origin information: own PM2.5 lags/rolling stats ending at t, weather of
    day t (the *_lag1 columns of row t+1), IDW neighbours at t, geography;
  * target-day information that is genuinely known in advance: calendar of
    t+h, the annual lag of t+h, and ERA5 day-of-year climatological weather
    priors computed from the training years only (no future weather).
Rolling origin: the 2022 test year is split into quarters and the models are
refit (expanding window) at the start of each quarter.
CQR (Romano et al., 2019): quantile models (alpha/2, 1-alpha/2) are trained
on targets older than 180 days before the refit date; the last 180 days form
the calibration set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import (CONFORMAL_ALPHA, CONFORMAL_WINDOW_DAYS, HORIZONS,
                    PROCESSED_DIR, rmse, set_global_seed)
from features_multimodal import (F2, F4, WEATHER_LAGGED, WEATHER_NOW,
                                 load_weather, weather_prior)
from modeling import fit_model, predict

ORIGIN_FEATS = [c for c in F2 if c.startswith(("pm_lag", "roll", "ema"))] + \
               [f"{v}_lag1" for v in WEATHER_LAGGED] + F4
TARGET_FEATS = ["t_doy_sin", "t_doy_cos", "t_dow_sin", "t_dow_cos", "t_month", "t_lag364",
                "h"] + [f"t_{v}" for v in WEATHER_NOW]
DIRECT_FEATS = list(dict.fromkeys(ORIGIN_FEATS + TARGET_FEATS))


# ---------------------------------------------------------------------------
# Conformal helpers
# ---------------------------------------------------------------------------
def cqr_correction(y, lo, hi, alpha=CONFORMAL_ALPHA) -> float:
    y, lo, hi = map(lambda a: np.asarray(a, float), (y, lo, hi))
    ok = ~np.isnan(y)
    s = np.maximum(lo[ok] - y[ok], y[ok] - hi[ok])
    n = len(s)
    if n == 0:
        return 0.0
    q = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(s, q, method="higher"))


def interval_metrics(y, lo, hi) -> dict:
    y, lo, hi = map(lambda a: np.asarray(a, float), (y, lo, hi))
    ok = ~np.isnan(y)
    return {"PICP": float(np.mean((y[ok] >= lo[ok]) & (y[ok] <= hi[ok])) * 100),
            "MPIW": float(np.mean(hi[ok] - lo[ok]))}


def online_cqr(test: pd.DataFrame, calib: pd.DataFrame, window=CONFORMAL_WINDOW_DAYS,
               alpha=CONFORMAL_ALPHA) -> pd.DataFrame:
    """Sliding-window CQR: the correction for day t uses conformity scores from
    the preceding ``window`` days whose truth was already observed (< t).
    ``calib`` and ``test`` need Date, y, q_lo, q_hi."""
    hist = calib[["Date", "y", "q_lo", "q_hi"]].dropna(subset=["y"]).copy()
    hist["s"] = np.maximum(hist.q_lo - hist.y, hist.y - hist.q_hi)
    hist["Date"] = pd.to_datetime(hist["Date"])
    test = test.copy()
    test["_d"] = pd.to_datetime(test["Date"])
    lo_out, hi_out, qs = np.empty(len(test)), np.empty(len(test)), np.empty(len(test))
    scores_dates = hist["Date"].values
    scores = hist["s"].values
    new_dates, new_scores = [], []
    for d, idx in test.groupby("_d").groups.items():
        all_d = np.concatenate([scores_dates, np.array(new_dates, dtype="datetime64[ns]")])
        all_s = np.concatenate([scores, np.array(new_scores)])
        sel = (all_d < np.datetime64(d)) & (all_d >= np.datetime64(d - pd.Timedelta(days=window)))
        s = all_s[sel]
        n = len(s)
        q = float(np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")) if n else 0.0
        pos = test.index.get_indexer(idx)
        rows = test.loc[idx]
        lo_out[pos] = rows.q_lo.values - q
        hi_out[pos] = rows.q_hi.values + q
        qs[pos] = q
        ok = rows.y.notna().values
        new_dates += [np.datetime64(d)] * int(ok.sum())
        new_scores += list(np.maximum(rows.q_lo.values[ok] - rows.y.values[ok], rows.y.values[ok] - rows.q_hi.values[ok]))
    test["pi_lo"], test["pi_hi"], test["q_conf"] = np.clip(lo_out, 0, None), hi_out, qs
    return test.drop(columns="_d")


# ---------------------------------------------------------------------------
def direct_dataset(feats: pd.DataFrame, weather: pd.DataFrame, h: int, prior_years: list[int]) -> pd.DataFrame:
    """One row per (City, origin t): origin features + target-day features."""
    f = feats[feats["in_span"] == 1].copy()
    f["origin"] = (pd.to_datetime(f["Date"]) - pd.Timedelta(days=1))
    f["tdate"] = (f["origin"] + pd.Timedelta(days=h)).dt.strftime("%Y-%m-%d")
    # targets only inside each city's reporting span; outside it the truth is unknown
    tgt = feats.loc[feats["in_span"] == 1, ["City", "Date", "pm25_obs", "pm25_obs_w", "is_imputed", "lag364"]].rename(
        columns={"Date": "tdate", "pm25_obs": "y_obs", "pm25_obs_w": "y_w",
                 "is_imputed": "t_imputed", "lag364": "t_lag364"})
    d = f[["City", "Date", "origin", "tdate", "region"] + ORIGIN_FEATS].merge(tgt, on=["City", "tdate"], how="inner")
    dt = pd.to_datetime(d["tdate"])
    d["t_doy_sin"] = np.sin(2 * np.pi * dt.dt.dayofyear / 365.25)
    d["t_doy_cos"] = np.cos(2 * np.pi * dt.dt.dayofyear / 365.25)
    d["t_dow_sin"] = np.sin(2 * np.pi * dt.dt.dayofweek / 7)
    d["t_dow_cos"] = np.cos(2 * np.pi * dt.dt.dayofweek / 7)
    d["t_month"] = dt.dt.month
    d["h"] = h
    pri = weather_prior(weather, prior_years, d[["City", "tdate"]].rename(columns={"tdate": "Date"}), WEATHER_NOW)
    pri = pri.rename(columns={v: f"t_{v}" for v in WEATHER_NOW}).rename(columns={"Date": "tdate"})
    d = d.merge(pri.drop_duplicates(["City", "tdate"]), on=["City", "tdate"], how="left")
    d["origin"] = d["origin"].dt.strftime("%Y-%m-%d")
    return d


def run(test_year: int = 2022, model_name: str = "LightGBM") -> pd.DataFrame:
    set_global_seed()
    feats = pd.read_pickle(PROCESSED_DIR / "features_monitored.pkl")
    weather = load_weather()
    alpha = CONFORMAL_ALPHA
    quarters = pd.date_range(f"{test_year}-01-01", periods=5, freq="QS")
    prior_years = list(range(2019, test_year))
    out = []
    for h in HORIZONS:
        d = direct_dataset(feats[feats["Date"] <= f"{test_year}-12-31"], weather, h, prior_years)
        for q0, q1 in zip(quarters[:-1], quarters[1:]):
            q0s, q1s = q0.strftime("%Y-%m-%d"), q1.strftime("%Y-%m-%d")
            cal0 = (q0 - pd.Timedelta(days=CONFORMAL_WINDOW_DAYS)).strftime("%Y-%m-%d")
            tr = d[(d.tdate < q0s) & (d.t_imputed == 0)]
            trq = tr[tr.tdate < cal0]
            cal = tr[tr.tdate >= cal0]
            te = d[(d.origin >= q0s) & (d.origin < q1s) & (d.tdate <= f"{test_year}-12-31")]
            # the origin must be inside the quarter and all training targets
            # strictly before the quarter start (no overlap with test targets)
            m = fit_model(model_name, tr[DIRECT_FEATS], tr.y_w, tr.tdate)
            mlo = fit_model(model_name, trq[DIRECT_FEATS], trq.y_w, trq.tdate, quantile=alpha / 2)
            mhi = fit_model(model_name, trq[DIRECT_FEATS], trq.y_w, trq.tdate, quantile=1 - alpha / 2)
            qc = cqr_correction(cal.y_obs, predict(mlo, cal[DIRECT_FEATS]), predict(mhi, cal[DIRECT_FEATS]))
            r = te[["City", "origin", "tdate", "y_obs", "t_imputed", "region", "pm_lag1"]].copy()
            r["h"] = h
            r["pred"] = predict(m, te[DIRECT_FEATS])
            lo, hi = predict(mlo, te[DIRECT_FEATS]), predict(mhi, te[DIRECT_FEATS])
            lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
            r["pi_lo"], r["pi_hi"] = np.clip(lo - qc, 0, None), hi + qc
            r["q_conf"] = qc
            out.append(r)
        cur = pd.concat([o for o in out if o.h.iloc[0] == h])
        ok = (cur.t_imputed == 0) & cur.y_obs.notna()
        im = interval_metrics(cur.loc[ok, "y_obs"], cur.loc[ok, "pi_lo"], cur.loc[ok, "pi_hi"])
        print(f"  h={h:2d}: RMSE={rmse(cur.loc[ok,'y_obs'], cur.loc[ok,'pred']):.3f} "
              f"persistence={rmse(cur.loc[ok,'y_obs'], cur.loc[ok,'pm_lag1']):.3f} "
              f"PICP={im['PICP']:.1f} MPIW={im['MPIW']:.1f}")
    res = pd.concat(out, ignore_index=True)
    res.to_pickle(PROCESSED_DIR / "preds_multihorizon.pkl")
    return res


if __name__ == "__main__":
    run()
