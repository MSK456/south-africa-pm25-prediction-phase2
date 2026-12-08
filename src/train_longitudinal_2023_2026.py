"""RQ4: longitudinal 2023-2025 evaluation, concept drift and the 2026 forecast.

Protocol (fully automated, nothing is tuned on 2023-2025 truth):
  * The model family and feature set are locked automatically: the GBDT and
    feature set with the lowest observed-row RMSE on the 2022 hold-out
    (train 2019-2021) in ``train_baselines_and_gbdt``.
  * Next-day strategies for every test year Y:
      Static       trained once on 2019-2022
      Walk-forward expanding retraining on 2019..Y-1
      Adaptive     walk-forward + exponential recency weights; the decay
                   lambda is chosen by training on 2019..Y-2 and validating
                   on Y-1 (both before Y) + online sliding-window CQR
  * 80% prediction intervals: Static and Walk-forward use split CQR calibrated
    once on the last 180 days before the test year; Adaptive recalibrates
    daily on the preceding 180 days of already observed scores.
  * Annual-issue forecasts (issued on 31 Dec of Y-1, no information from Y):
    calendar + geography + last-year PM2.5 + ERA5 day-of-year climatological
    weather priors; used to score Phase 1's 2023 forecast fairly and to
    produce the full-year 2026 forecast with CQR intervals.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

from config import (CONFORMAL_ALPHA, CONFORMAL_WINDOW_DAYS, LONGITUDINAL_YEARS,
                    PHASE1_DIR, PROCESSED_DIR, RECENCY_LAMBDAS, rmse,
                    set_global_seed)
from features_multimodal import (FEATURE_SETS, WEATHER_NOW, add_calendar,
                                 load_meta, load_weather, weather_features,
                                 weather_prior)
from modeling import GBDTS, fit_model, predict, recency_weights
from train_forecasting import cqr_correction, interval_metrics, online_cqr

ALPHA = CONFORMAL_ALPHA


def locked_config() -> dict:
    p = pd.read_pickle(PROCESSED_DIR / "preds_temporal_2022.pkl")
    p = p[p["model"].isin(GBDTS) & (p["target_variant"] == "winsorized") & (p["is_imputed"] == 0)]
    r = p.groupby(["model", "featureset"]).apply(lambda g: rmse(g.y_obs, g.pred), include_groups=False)
    (model, fset), best = r.idxmin(), float(r.min())
    cfg = {"model": model, "featureset": fset, "rmse_2022_obs": best,
           "rule": "lowest observed-row RMSE on the 2022 hold-out (train 2019-2021)"}
    (PROCESSED_DIR / "locked_config.json").write_text(json.dumps(cfg, indent=2))
    return cfg


def year_of(d):
    return pd.to_datetime(d).dt.year


def obs_rows(df):
    return df[(df["is_imputed"] == 0) & (df["in_span"] == 1)]


# ---------------------------------------------------------------------------
# Next-day longitudinal strategies
# ---------------------------------------------------------------------------
def next_day_strategies(feats, cfg, base_end_year, test_years):
    cols = FEATURE_SETS[cfg["featureset"]]
    model = cfg["model"]
    feats = feats.copy()
    feats["Year"] = year_of(feats["Date"])
    keep = ["City", "Date", "Year", "pm25_obs", "is_imputed", "region"]
    out, lam_log = [], []

    def train(rows, w=None, quantile=None, name=model):
        return fit_model(name, rows[cols], rows["pm25_obs_w"], rows["Date"], weights=w, quantile=quantile)

    def q_models(rows, w=None):
        cut = (pd.to_datetime(rows["Date"]).max() - pd.Timedelta(days=CONFORMAL_WINDOW_DAYS)).strftime("%Y-%m-%d")
        tr, cal = rows[rows["Date"] <= cut], rows[rows["Date"] > cut]
        wt = None if w is None else w[(rows["Date"] <= cut).values]
        lo = train(tr, wt, ALPHA / 2, "LightGBM")
        hi = train(tr, wt, 1 - ALPHA / 2, "LightGBM")
        return lo, hi, cal

    def qpred(lo, hi, X):
        a, b = predict(lo, X[cols]), predict(hi, X[cols])
        return np.minimum(a, b), np.maximum(a, b)

    base = obs_rows(feats[feats["Year"] <= base_end_year])
    static_m = train(base)
    s_lo, s_hi, s_cal = q_models(base)
    s_q = cqr_correction(s_cal["pm25_obs"], *qpred(s_lo, s_hi, s_cal))

    for Y in test_years:
        test = feats[(feats["Year"] == Y) & (feats["in_span"] == 1)]
        if test.empty:
            continue
        hist = obs_rows(feats[feats["Year"] < Y])
        # 1. static
        r = test[keep].copy()
        r["strategy"], r["pred"] = "Static", predict(static_m, test[cols])
        lo, hi = qpred(s_lo, s_hi, test)
        r["pi_lo"], r["pi_hi"] = np.clip(lo - s_q, 0, None), hi + s_q
        out.append(r)
        # 2. walk-forward
        wf = train(hist)
        w_lo, w_hi, w_cal = q_models(hist)
        w_q = cqr_correction(w_cal["pm25_obs"], *qpred(w_lo, w_hi, w_cal))
        r = test[keep].copy()
        r["strategy"], r["pred"] = "Walk-forward", predict(wf, test[cols])
        lo, hi = qpred(w_lo, w_hi, test)
        r["pi_lo"], r["pi_hi"] = np.clip(lo - w_q, 0, None), hi + w_q
        out.append(r)
        # 3. adaptive: choose lambda on Y-1 using models trained on <= Y-2
        inner_tr = obs_rows(feats[feats["Year"] <= Y - 2])
        inner_va = obs_rows(feats[feats["Year"] == Y - 1])
        scores = {}
        for lam in RECENCY_LAMBDAS:
            w = recency_weights(inner_tr["Date"], f"{Y-2}-12-31", lam)
            m = train(inner_tr, w)
            scores[lam] = rmse(inner_va["pm25_obs"], predict(m, inner_va[cols]))
        lam_star = min(scores, key=scores.get)
        lam_log.append({"test_year": Y, "chosen_lambda": lam_star,
                        **{f"val_rmse_lambda_{k}": v for k, v in scores.items()}})
        w = recency_weights(hist["Date"], f"{Y-1}-12-31", lam_star)
        ad = train(hist, w)
        a_lo, a_hi, a_cal = q_models(hist, w)
        cal = a_cal[["Date"]].copy()
        cal["y"] = a_cal["pm25_obs"].values
        cal["q_lo"], cal["q_hi"] = qpred(a_lo, a_hi, a_cal)
        r = test[keep].copy()
        r["strategy"], r["pred"] = "Adaptive", predict(ad, test[cols])
        r["y"] = r["pm25_obs"]
        r["q_lo"], r["q_hi"] = qpred(a_lo, a_hi, test)
        r = online_cqr(r, cal).drop(columns=["y", "q_lo", "q_hi", "q_conf"])
        out.append(r)
        cur = pd.concat(out[-3:], ignore_index=True)
        cur = cur[cur["is_imputed"] == 0]
        print(f"  {Y}: " + " | ".join(
            f"{s}={rmse(g['pm25_obs'], g['pred']):.2f} "
            f"PICP={interval_metrics(g['pm25_obs'], g['pi_lo'], g['pi_hi'])['PICP']:.1f}"
            for s, g in cur.groupby('strategy')) + f" | lambda*={lam_star}")
    res = pd.concat(out, ignore_index=True)
    return res, pd.DataFrame(lam_log)


# ---------------------------------------------------------------------------
# Concept drift
# ---------------------------------------------------------------------------
def psi(base, new, bins=10):
    edges = np.unique(np.quantile(base, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    b = np.histogram(base, edges)[0] / len(base) + 1e-4
    n = np.histogram(new, edges)[0] / len(new) + 1e-4
    return float(np.sum((n - b) * np.log(n / b)))


def drift(panel, base_end_year, test_years):
    p = panel[(panel["in_span"] == 1) & (panel["is_imputed"] == 0)].copy()
    p["Year"] = year_of(p["Date"])
    rows = []
    for city, g in list(p.groupby("City")) + [("All cities", p)]:
        b = g[g["Year"] <= base_end_year]["pm25_obs_w"].values
        if len(b) < 30:
            continue
        for Y in test_years:
            n = g[g["Year"] == Y]["pm25_obs_w"].values
            if len(n) < 30:
                continue
            ks = ks_2samp(b, n)
            rows.append({"City": city, "Year": Y, "N base": len(b), "N year": len(n),
                         "Mean base": b.mean(), "Mean year": n.mean(), "Mean shift": n.mean() - b.mean(),
                         "Std ratio": n.std() / b.std(), "KS": ks.statistic, "KS p": ks.pvalue,
                         "Wasserstein": wasserstein_distance(b, n), "PSI": psi(b, n)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Annual-issue (long-horizon) forecasts
# ---------------------------------------------------------------------------
LH_STATIC = ["Lat", "Long", "elevation_m", "dist_to_coast_km"]
LH_FEATS = ["doy_sin", "doy_cos", "dow_sin", "dow_cos", "month", "dayofweek"] + LH_STATIC + \
           ["ly_mean7", "ly_city_mean"] + WEATHER_NOW


def lh_frame(panel, weather, meta, cities, start, end, issue_year_end):
    """Rows for (city, day) in [start, end]; PM2.5 inputs use data <= issue_year_end only."""
    dates = pd.date_range(start, end, freq="D").strftime("%Y-%m-%d")
    f = pd.DataFrame([(c, d) for c in cities for d in dates], columns=["City", "Date"])
    f = add_calendar(f)
    f = f.merge(meta[["City", "region"] + LH_STATIC], on="City", how="left")
    obs = panel[(panel["is_imputed"] == 0) & (panel["in_span"] == 1) & (panel["Date"] <= issue_year_end)]
    s = obs.pivot_table(index="Date", columns="City", values="pm25_obs_w")
    full = pd.date_range("2018-01-01", end, freq="D").strftime("%Y-%m-%d")
    s = s.reindex(full)
    r7 = s.rolling(7, min_periods=2).mean()                # mean of days d-6..d
    ly = r7.shift(368)                                       # centred near d-371 (prior year)
    f["ly_mean7"] = [ly.at[d, c] if c in ly.columns else np.nan for c, d in zip(f.City, f.Date)]
    yr = obs.assign(Y=year_of(obs["Date"])).groupby(["City", "Y"])["pm25_obs_w"].mean()
    f["ly_city_mean"] = [yr.get((c, int(d[:4]) - 1), np.nan) for c, d in zip(f.City, f.Date)]
    w = weather_features(weather)[["City", "Date"] + WEATHER_NOW]
    return f.merge(w, on=["City", "Date"], how="left")


def lh_forecasts(panel, weather, meta, model, first_year, years):
    """For each forecast year Y: train on [first_year, Y-1] observed rows with
    actual weather, forecast Y with (a) climatological priors (prospective) and
    (b) actual ERA5 weather (hindcast, diagnostic). CQR correction for Y uses
    the out-of-sample prospective forecast of Y-1."""
    weather_last = weather.dropna(subset=["temp_mean"])["Date"].max()
    obs_all = panel[(panel["is_imputed"] == 0) & (panel["in_span"] == 1)]
    out, prev_scores = [], None
    for Y in years:
        tr_cities = sorted(obs_all["City"].unique())
        trf = lh_frame(panel, weather, meta, tr_cities, f"{first_year}-01-01", f"{Y-1}-12-31", f"{Y-1}-12-31")
        trf = trf.merge(obs_all[["City", "Date", "pm25_obs", "pm25_obs_w"]], on=["City", "Date"], how="inner")
        active = sorted(obs_all[year_of(obs_all["Date"]) == Y - 1]["City"].unique())
        tef = lh_frame(panel, weather, meta, active, f"{Y}-01-01", f"{Y}-12-31", f"{Y-1}-12-31")
        tef_prior = weather_prior(weather, list(range(first_year, Y)), tef, WEATHER_NOW)
        m = fit_model(model, trf[LH_FEATS], trf["pm25_obs_w"], trf["Date"])
        lo_m = fit_model("LightGBM", trf[LH_FEATS], trf["pm25_obs_w"], trf["Date"], quantile=ALPHA / 2)
        hi_m = fit_model("LightGBM", trf[LH_FEATS], trf["pm25_obs_w"], trf["Date"], quantile=1 - ALPHA / 2)
        r = tef_prior[["City", "Date", "region"]].copy()
        r["year"] = Y
        r["pred_prior"] = predict(m, tef_prior[LH_FEATS])
        lo, hi = predict(lo_m, tef_prior[LH_FEATS]), predict(hi_m, tef_prior[LH_FEATS])
        r["q_lo"], r["q_hi"] = np.minimum(lo, hi), np.maximum(lo, hi)
        has_w = tef["Date"] <= weather_last
        r["pred_actual_weather"] = np.nan
        if has_w.any():
            r.loc[has_w.values, "pred_actual_weather"] = predict(m, tef.loc[has_w, LH_FEATS])
        qc = cqr_correction(*prev_scores) if prev_scores is not None else np.nan
        r["q_conf"] = qc
        r["pi_lo"] = np.clip(r["q_lo"] - (qc if not np.isnan(qc) else 0), 0, None)
        r["pi_hi"] = r["q_hi"] + (qc if not np.isnan(qc) else 0)
        truth = panel[["City", "Date", "pm25_obs", "is_imputed"]]
        r = r.merge(truth, on=["City", "Date"], how="left")
        ok = r["pm25_obs"].notna()
        prev_scores = (r.loc[ok, "pm25_obs"].values, r.loc[ok, "q_lo"].values, r.loc[ok, "q_hi"].values) if ok.any() else None
        out.append(r)
        if ok.any():
            print(f"  annual-issue {Y}: RMSE prior={rmse(r.loc[ok,'pm25_obs'], r.loc[ok,'pred_prior']):.2f} "
                  f"(n={ok.sum()}, cities={len(active)}, CQR q={qc:.2f})")
        else:
            print(f"  annual-issue {Y}: forecast only ({len(active)} cities, CQR q={qc:.2f})")
    return pd.concat(out, ignore_index=True)


def phase1_2023(panel):
    fc = pd.read_csv(PHASE1_DIR / "data/processed/future_forecast_2022_2023.csv")
    fc = fc[fc["Date"] >= "2023-01-01"]
    m = fc.merge(panel[(panel["is_imputed"] == 0)][["City", "Date", "pm25_obs"]], on=["City", "Date"], how="inner")
    return m.rename(columns={"Predicted_PM25": "pred_phase1"})


def run(base_end_year: int = 2022, test_years=None, dev: bool = False) -> None:
    set_global_seed()
    status = json.loads((PROCESSED_DIR / "data_status.json").read_text())
    if test_years is None:
        test_years = LONGITUDINAL_YEARS
    if not dev and not status.get("has_longitudinal"):
        print("  2023-2025 WAQI files missing: longitudinal experiments skipped.")
        return
    tag = "_dev" if dev else ""
    feats = pd.read_pickle(PROCESSED_DIR / "features_monitored.pkl")
    panel = pd.read_csv(PROCESSED_DIR / "za_pm25_2019_2025.csv")
    weather, meta = load_weather(), load_meta()
    cfg = locked_config()
    print(f"  locked configuration: {cfg}")
    nd, lam = next_day_strategies(feats, cfg, base_end_year, test_years)
    nd.to_pickle(PROCESSED_DIR / f"preds_longitudinal{tag}.pkl")
    lam.to_csv(PROCESSED_DIR / f"adaptive_lambda_selection{tag}.csv", index=False)
    drift(panel, base_end_year, test_years).to_csv(PROCESSED_DIR / f"drift_metrics{tag}.csv", index=False)
    years = [base_end_year] + list(test_years)
    if not dev:
        years = years + [2026]
    lh = lh_forecasts(panel, weather, meta, cfg["model"], 2019, years)
    lh.to_pickle(PROCESSED_DIR / f"preds_annual_issue{tag}.pkl")
    if not dev:
        phase1_2023(panel).to_pickle(PROCESSED_DIR / "phase1_2023_vs_actual.pkl")
        hold = PROCESSED_DIR / "za_pm25_2026_holdout.csv"
        if hold.exists():
            h = pd.read_csv(hold)
            f26 = lh[lh["year"] == 2026].drop(columns=["pm25_obs", "is_imputed"]).merge(h, on=["City", "Date"], how="inner")
            f26.to_pickle(PROCESSED_DIR / "forecast_2026_vs_actual.pkl")
            print(f"  2026 ex-post check: {len(f26)} observed days, RMSE prior="
                  f"{rmse(f26.pm25_obs, f26.pred_prior):.2f}")


if __name__ == "__main__":
    import sys
    if "--dev" in sys.argv:
        run(base_end_year=2020, test_years=[2021, 2022], dev=True)
    else:
        run()
