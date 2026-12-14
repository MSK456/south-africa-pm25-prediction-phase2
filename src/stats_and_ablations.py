"""Statistical tests and all paper tables (CSV + LaTeX).

* Paired circular block bootstrap over dates (block = 7 days, 1000
  resamples) for 95% confidence intervals of RMSE and RMSE differences; all
  cities of a resampled date stay together, so cross-city correlation is
  preserved.
* Wilcoxon signed-rank tests on per-date mean squared error differences.
Metrics are computed on observed rows (is_imputed == 0) with the unclipped
observed value as truth unless a column says "all rows".
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from config import (BOOTSTRAP_BLOCK_DAYS, MONITORED_CITIES, N_BOOTSTRAP, PHASE1_DIR,
                    PROCESSED_DIR, SEED, TABLES_DIR, UNMONITORED_CITIES,
                    ALL_CITY_COORDS, haversine_km, mae, rmse, save_table)
from train_forecasting import interval_metrics

P = PROCESSED_DIR


def exists(name):
    return (P / name).exists()


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------
def _per_date(dates, e2):
    d = pd.DataFrame({"Date": dates, "e2": e2}).groupby("Date")["e2"].agg(["sum", "count"])
    return d


def block_bootstrap(dates, y, pa, pb=None, n=N_BOOTSTRAP, block=BOOTSTRAP_BLOCK_DAYS, seed=SEED):
    """Return dict with RMSE CI for a (and b, and a-b if pb is given)."""
    y, pa = np.asarray(y, float), np.asarray(pa, float)
    ok = ~np.isnan(y) & ~np.isnan(pa)
    if pb is not None:
        pb = np.asarray(pb, float)
        ok &= ~np.isnan(pb)
    dates = np.asarray(dates)[ok]
    da = _per_date(dates, (y[ok] - pa[ok]) ** 2)
    sa, cnt = da["sum"].values, da["count"].values
    sb = _per_date(dates, (y[ok] - pb[ok]) ** 2)["sum"].values if pb is not None else None
    D = len(sa)
    nb = int(np.ceil(D / block))
    r = np.random.default_rng(seed)
    ra, rb = np.empty(n), np.empty(n)
    for i in range(n):
        idx = ((r.integers(0, D, nb)[:, None] + np.arange(block)) % D).ravel()[:D]
        c = cnt[idx].sum()
        ra[i] = np.sqrt(sa[idx].sum() / c)
        if sb is not None:
            rb[i] = np.sqrt(sb[idx].sum() / c)
    out = {"rmse_a": float(np.sqrt(sa.sum() / cnt.sum())),
           "ci_a": (float(np.percentile(ra, 2.5)), float(np.percentile(ra, 97.5)))}
    if sb is not None:
        diff = ra - rb
        out.update({"rmse_b": float(np.sqrt(sb.sum() / cnt.sum())),
                    "diff": out["rmse_a"] - float(np.sqrt(sb.sum() / cnt.sum())),
                    "ci_diff": (float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5)))})
        md = (sa / cnt) - (sb / cnt)
        out["wilcoxon_p"] = float(wilcoxon(md).pvalue) if np.any(md != 0) else 1.0
    return out


def fmt_p(p):
    if p is None or np.isnan(p):
        return "--"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def fmt_ci(ci):
    return f"[{ci[0]:.2f}, {ci[1]:.2f}]"


# ---------------------------------------------------------------------------
def table1():
    ys = pd.read_csv(TABLES_DIR / "dataset_year_summary.csv")
    t = ys[["Year", "Active cities", "Span rows", "Observed rows", "Imputed %", "Mean PM2.5 (obs)",
            "Outliers >500", "Not reporting"]].copy()
    t["Year"] = t["Year"].astype(str)
    save_table(t, "table1_dataset_2019_2025_summary", align="lrrrrrrp{3.2cm}", float_fmt="{:.1f}")
    panel = pd.read_csv(P / "za_pm25_2019_2025.csv")
    span = panel[panel["in_span"] == 1]
    tot = {"Span rows": len(span), "Observed rows": int((span["is_imputed"] == 0).sum()),
           "Imputed %": 100 * float((span["is_imputed"] == 1).mean()),
           "Outliers >500": int(ys["Outliers >500"].sum())}
    hold = P / "za_pm25_2026_holdout.csv"
    if hold.exists():
        h = pd.read_csv(hold)
        h = h[h["pm25_obs"].notna()]
        tot.update({"Rows 2026": len(h), "Cities 2026": h["City"].nunique(), "Last date 2026": h["Date"].max()})
    pd.DataFrame([tot]).to_csv(TABLES_DIR / "dataset_totals.csv", index=False)
    w = pd.read_csv(P.parent / "external" / "era5_daily_weather.csv")
    meta = pd.read_csv(P.parent / "external" / "city_metadata.csv")
    from features_multimodal import region_of
    meta["region"] = meta.apply(region_of, axis=1)
    w = w[(w["Date"] <= "2025-12-31") & w["City"].isin(MONITORED_CITIES)].merge(meta[["City", "region"]], on="City")
    e = w.groupby("region")[["temp_mean", "humidity_mean", "wind_speed_mean", "blh_mean", "precipitation",
                              "ventilation_index"]].mean().reset_index()
    e.columns = ["Region", "Temp (C)", "RH (%)", "Wind (m/s)", "BLH (m)", "Precip (mm/d)", "VI (m2/s)"]
    e.insert(1, "Cities", e["Region"].map(meta[meta.monitored == 1].groupby("region").size()))
    save_table(e, "table1b_era5_by_region", float_fmt="{:.1f}")


def table2():
    a = pd.read_csv(P / "leakage_audit_raw.csv")
    ref = json.loads((P / "phase1_reference.json").read_text())
    frozen = pd.DataFrame([{"Variant": "Phase 1 frozen result (reported)", "Model": "CatBoost",
                            "RMSE (all rows)": ref["datesplit_cb_rmse"], "N all": np.nan,
                            "RMSE (observed)": np.nan, "N observed": np.nan}])
    t = pd.concat([frozen, a], ignore_index=True)
    for c in ("N all", "N observed"):
        t[c] = t[c].map(lambda v: "--" if pd.isna(v) else f"{int(v)}")
    save_table(t, "table2_phase1_vs_causal_audit", align="p{4.6cm}lrrrr")


def table3():
    p = pd.read_pickle(P / "preds_temporal_2022.pkl")
    o = p[p["is_imputed"] == 0]
    if exists("preds_stgnn_temporal_2022.pkl"):
        g = pd.read_pickle(P / "preds_stgnn_temporal_2022.pkl")
        g = g[g["in_span"] & g["y_obs"].notna()]
        g["featureset"], g["target_variant"] = "F2+F3+F4 (graph)", "winsorized"
        o = pd.concat([o, g[["City", "Date", "y_obs", "model", "featureset", "target_variant", "pred"]]])
    cfg = json.loads((P / "locked_config.json").read_text()) if exists("locked_config.json") else None
    from train_baselines_and_gbdt import MAIN_SET
    best_key = None
    main = o[(o["featureset"].isin([MAIN_SET, "-", "F2+F3+F4 (graph)"])) & (o["target_variant"] == "winsorized")]
    keys = main.groupby(["model", "featureset"]).size().index.tolist()
    # reference for significance tests = best GBDT with the main feature set
    gb = main[main["model"].isin(["CatBoost", "XGBoost", "LightGBM"])]
    best_model = gb.groupby("model").apply(lambda g: rmse(g.y_obs, g.pred), include_groups=False).idxmin()
    ref = main[main["model"] == best_model].set_index(["City", "Date"])["pred"]
    rows = []
    order = ["Persistence", "Seasonal naive (7 d)", "Climatology", "Ridge", "RF", "XGBoost", "CatBoost",
             "LightGBM", "ST-GNN (GCN)", "ST-GNN (GAT)"]
    for mname in order:
        g = main[main["model"] == mname]
        if g.empty:
            continue
        g = g.set_index(["City", "Date"]).join(ref.rename("ref"), how="inner").reset_index()
        bs = block_bootstrap(g["Date"], g["y_obs"], g["pred"], None if mname == best_model else g["ref"])
        all_rows = p[(p["model"] == mname) & (p["featureset"] == g["featureset"].iloc[0])]
        rows.append({"Model": mname, "Features": g["featureset"].iloc[0], "RMSE": bs["rmse_a"],
                     "95% CI": fmt_ci(bs["ci_a"]), "MAE": mae(g.y_obs, g.pred),
                     "RMSE all rows": rmse(all_rows.y_all, all_rows.pred) if len(all_rows) else np.nan,
                     "dRMSE vs best": bs.get("diff", 0.0),
                     "p (Wilcoxon)": fmt_p(bs.get("wilcoxon_p", np.nan)) if mname != best_model else "ref",
                     "N": len(g)})
    t = pd.DataFrame(rows)
    t["N"] = t["N"].astype(str)
    save_table(t, "table3_temporal_and_ablation", align="llrlrrrrr")

    # ablation (each GBDT, each feature set; p-value vs previous step)
    steps = ["F1", "F1+F2", "F1+F2+F3lag", "F1+F2+F3", "F1+F2+F3+F4", "F1+F2+F3+F4+F5"]
    rows = []
    for mname in ("CatBoost", "XGBoost", "LightGBM"):
        prev = None
        for s in steps:
            g = o[(o["model"] == mname) & (o["featureset"] == s) & (o["target_variant"] == "winsorized")]
            if g.empty:
                continue
            g = g.set_index(["City", "Date"])
            if prev is not None:
                j = g.join(prev["pred"].rename("prev"), how="inner").reset_index()
                bs = block_bootstrap(j["Date"], j["y_obs"], j["pred"], j["prev"])
            else:
                j = g.reset_index()
                bs = block_bootstrap(j["Date"], j["y_obs"], j["pred"])
            rows.append({"Model": mname, "Features": s, "RMSE": bs["rmse_a"], "95% CI": fmt_ci(bs["ci_a"]),
                         "dRMSE vs previous": bs.get("diff", np.nan),
                         "CI of d": fmt_ci(bs["ci_diff"]) if "ci_diff" in bs else "--",
                         "p (Wilcoxon)": fmt_p(bs.get("wilcoxon_p", np.nan))})
            prev = g
        # outlier ablation
        raw = o[(o["model"] == mname) & (o["target_variant"] == "raw")]
        win = o[(o["model"] == mname) & (o["target_variant"] == "winsorized") & (o["featureset"] == MAIN_SET)]
        if len(raw):
            j = raw.set_index(["City", "Date"]).join(win.set_index(["City", "Date"])["pred"].rename("w"), how="inner").reset_index()
            bs = block_bootstrap(j["Date"], j["y_obs"], j["pred"], j["w"])
            rows.append({"Model": mname, "Features": MAIN_SET + " raw target (no winsorizing)", "RMSE": bs["rmse_a"],
                         "95% CI": fmt_ci(bs["ci_a"]), "dRMSE vs previous": bs["diff"],
                         "CI of d": fmt_ci(bs["ci_diff"]), "p (Wilcoxon)": fmt_p(bs["wilcoxon_p"])})
    save_table(pd.DataFrame(rows), "table3b_feature_ablation", align="llrlrll")


def table4():
    l = pd.read_pickle(P / "preds_loco.pkl")
    l = l[l["is_imputed"] == 0]
    cols = {("XGBoost (Phase 1 replica)", "Coords (Phase 1)"): "P1 replica",
            ("CatBoost", "Coords (Phase 1)"): "Coords CB", ("CatBoost", "F3 weather"): "F3 CB",
            ("CatBoost", "F3+F4 weather+IDW"): "F3+F4 CB", ("LightGBM", "F3+F4 weather+IDW"): "F3+F4 LGBM",
            ("CatBoost", "F3+F4 no coordinates"): "F3+F4 noXY CB"}
    p1 = pd.read_csv(PHASE1_DIR / "results/tables/loco_cv_rmse.csv").set_index("Left-Out City")["LOCO RMSE"]
    s = None
    if exists("preds_stgnn_loco.pkl"):
        s = pd.read_pickle(P / "preds_stgnn_loco.pkl")
        s = s[s["y_obs"].notna()]
    rows = []
    for c in MONITORED_CITIES:
        r = {"City": c, "Phase 1 (frozen, all rows)": float(p1[c])}
        for (m, f), name in cols.items():
            g = l[(l["City"] == c) & (l["model"] == m) & (l["featureset"] == f)]
            r[name] = rmse(g.y_obs, g.pred)
        if s is not None:
            g = s[s["City"] == c]
            r["ST-GNN"] = rmse(g.y_obs, g.pred)
        rows.append(r)
    t = pd.DataFrame(rows)
    avg = {"City": "Average"} | {c: t[c].mean() for c in t.columns if c != "City"}
    t = pd.concat([t, pd.DataFrame([avg])], ignore_index=True)
    save_table(t, "table4_loco_and_unmonitored")
    # significance of the F3+F4 improvement over coords (pooled LOCO predictions)
    a = l[(l["model"] == "CatBoost") & (l["featureset"] == "F3+F4 weather+IDW")].set_index(["City", "Date"])
    b = l[(l["model"] == "CatBoost") & (l["featureset"] == "Coords (Phase 1)")].set_index(["City", "Date"])
    j = a.join(b["pred"].rename("b"), how="inner").reset_index()
    bs = block_bootstrap(j["Date"], j["y_obs"], j["pred"], j["b"])
    sig = [{"Comparison": "LOCO pooled: F3+F4 CB vs Coords CB", "RMSE a": bs["rmse_a"], "RMSE b": bs["rmse_b"],
            "dRMSE": bs["diff"], "95% CI": fmt_ci(bs["ci_diff"]), "p (Wilcoxon)": fmt_p(bs["wilcoxon_p"])}]
    if s is not None:
        j2 = a.join(s.set_index(["City", "Date"])["pred"].rename("g"), how="inner").reset_index()
        bs2 = block_bootstrap(j2["Date"], j2["y_obs"], j2["g"], j2["pred"])
        sig.append({"Comparison": "LOCO pooled: ST-GNN vs F3+F4 CB", "RMSE a": bs2["rmse_a"], "RMSE b": bs2["rmse_b"],
                    "dRMSE": bs2["diff"], "95% CI": fmt_ci(bs2["ci_diff"]), "p (Wilcoxon)": fmt_p(bs2["wilcoxon_p"])})
    save_table(pd.DataFrame(sig), "table4c_loco_significance", align="p{4cm}rrrlr")

    # unmonitored municipalities
    u = pd.read_pickle(P / "preds_unmonitored_2022.pkl")
    p1u = pd.read_csv(PHASE1_DIR / "results/tables/no_station_predictions.csv").set_index("City")["Mean Predicted PM2.5"]
    su = pd.read_pickle(P / "preds_stgnn_unmonitored_2022.pkl") if exists("preds_stgnn_unmonitored_2022.pkl") else None
    panel = pd.read_csv(P / "za_pm25_2019_2025.csv")
    obs22 = panel[(panel["Date"] >= "2022-01-01") & (panel["Date"] <= "2022-12-31") & (panel["is_imputed"] == 0)]
    rows = []
    for c in UNMONITORED_CITIES:
        r = {"City": c, "Phase 1": float(p1u[c])}
        for (m, f), name in ((("CatBoost", "Coords (Phase 1)"), "Coords CB"),
                             (("CatBoost", "F3+F4 weather+IDW"), "F3+F4 CB"),
                             (("LightGBM", "F3+F4 weather+IDW"), "F3+F4 LGBM"),
                             (("CatBoost", "F3+F4 no coordinates"), "F3+F4 noXY CB")):
            g = u[(u["City"] == c) & (u["model"] == m) & (u["featureset"] == f)]
            r[name] = g["pred"].mean()
            if name == "F3+F4 CB":
                r["F3+F4 CB daily SD"] = g["pred"].std()
        if su is not None:
            r["ST-GNN"] = su[su["City"] == c]["pred"].mean()
        lat, lon = ALL_CITY_COORDS[c]
        d = {s: haversine_km(lat, lon, *ALL_CITY_COORDS[s]) for s in MONITORED_CITIES}
        near = min(d, key=d.get)
        r["Nearest station"] = f"{near} ({d[near]:.0f} km)"
        r["Nearest 2022 obs mean"] = obs22[obs22["City"] == near]["pm25_obs"].mean()
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(P / "unmonitored_summary_raw.csv", index=False)
    save_table(t, "table4b_unmonitored_2022", align="lrrrrrrrp{2.3cm}r")


def table5():
    if not exists("preds_longitudinal.pkl"):
        print("  table5: longitudinal predictions missing (2023-2025 data not present)")
        return
    d = pd.read_pickle(P / "preds_longitudinal.pkl")
    d = d[d["is_imputed"] == 0]
    rows = []
    for (Y, s), g in d.groupby(["Year", "strategy"], sort=True):
        im = interval_metrics(g.pm25_obs, g.pi_lo, g.pi_hi)
        rows.append({"Year": str(Y), "Strategy": s, "Task": "next day", "RMSE": rmse(g.pm25_obs, g.pred),
                     "MAE": mae(g.pm25_obs, g.pred), "Bias": float((g.pred - g.pm25_obs).mean()),
                     "PICP %": im["PICP"], "MPIW": im["MPIW"], "N": str(len(g)), "Cities": str(g.City.nunique())})
    lh = pd.read_pickle(P / "preds_annual_issue.pkl")
    p1 = pd.read_pickle(P / "phase1_2023_vs_actual.pkl")
    # common set: observed (non-imputed) 2023 rows covered by both forecasts; truth from the causal panel
    lo = lh[(lh["is_imputed"] == 0) & lh["pm25_obs"].notna()]
    j = p1.drop(columns=["pm25_obs"]).merge(
        lo[["City", "Date", "pm25_obs", "pred_prior", "pred_actual_weather", "pi_lo", "pi_hi"]],
        on=["City", "Date"], how="inner")
    rows.append({"Year": "2023", "Strategy": "Phase 1 recursive forecast", "Task": "annual issue",
                 "RMSE": rmse(j.pm25_obs, j.pred_phase1), "MAE": mae(j.pm25_obs, j.pred_phase1),
                 "Bias": float((j.pred_phase1 - j.pm25_obs).mean()), "PICP %": np.nan, "MPIW": np.nan,
                 "N": str(len(j)), "Cities": str(j.City.nunique())})
    for Y, g in lh[(lh["pm25_obs"].notna()) & (lh["is_imputed"] == 0) & (lh["year"] >= 2023)].groupby("year"):
        g2 = j if Y == 2023 else g
        im = interval_metrics(g2.pm25_obs, g2.pi_lo, g2.pi_hi)
        rows.append({"Year": str(Y), "Strategy": "Annual-issue (climatological weather)", "Task": "annual issue",
                     "RMSE": rmse(g2.pm25_obs, g2.pred_prior), "MAE": mae(g2.pm25_obs, g2.pred_prior),
                     "Bias": float((g2.pred_prior - g2.pm25_obs).mean()), "PICP %": im["PICP"], "MPIW": im["MPIW"],
                     "N": str(len(g2)), "Cities": str(g2.City.nunique())})
        ok = g2.pred_actual_weather.notna()
        rows.append({"Year": str(Y), "Strategy": "Annual-issue (actual ERA5 weather, diagnostic)", "Task": "annual issue",
                     "RMSE": rmse(g2.pm25_obs[ok], g2.pred_actual_weather[ok]), "MAE": mae(g2.pm25_obs[ok], g2.pred_actual_weather[ok]),
                     "Bias": float((g2.pred_actual_weather[ok] - g2.pm25_obs[ok]).mean()), "PICP %": np.nan, "MPIW": np.nan,
                     "N": str(int(ok.sum())), "Cities": str(g2[ok].City.nunique())})
    if exists("forecast_2026_vs_actual.pkl"):
        f = pd.read_pickle(P / "forecast_2026_vs_actual.pkl")
        im = interval_metrics(f.pm25_obs, f.pi_lo, f.pi_hi)
        rows.append({"Year": "2026 (ex post)", "Strategy": "Annual-issue (climatological weather)", "Task": "annual issue",
                     "RMSE": rmse(f.pm25_obs, f.pred_prior), "MAE": mae(f.pm25_obs, f.pred_prior),
                     "Bias": float((f.pred_prior - f.pm25_obs).mean()), "PICP %": im["PICP"], "MPIW": im["MPIW"],
                     "N": str(len(f)), "Cities": str(f.City.nunique())})
    t = pd.DataFrame(rows)
    save_table(t, "table5_longitudinal_2023_2025_and_2026", align="llp{2.6cm}rrrrrrr")
    # significance: adaptive / walk-forward vs static, pooled 2023-2025
    sig = []
    piv = d.pivot_table(index=["City", "Date", "pm25_obs"], columns="strategy", values="pred").reset_index()
    for a, b in (("Walk-forward", "Static"), ("Adaptive", "Static"), ("Adaptive", "Walk-forward")):
        bs = block_bootstrap(piv["Date"], piv["pm25_obs"], piv[a], piv[b])
        sig.append({"Comparison": f"{a} vs {b} (2023-2025 pooled)", "RMSE a": bs["rmse_a"], "RMSE b": bs["rmse_b"],
                    "dRMSE": bs["diff"], "95% CI": fmt_ci(bs["ci_diff"]), "p (Wilcoxon)": fmt_p(bs["wilcoxon_p"])})
    bs = block_bootstrap(j["Date"], j["pm25_obs"], j["pred_prior"], j["pred_phase1"])
    sig.append({"Comparison": "2023 annual-issue vs Phase 1 recursive", "RMSE a": bs["rmse_a"], "RMSE b": bs["rmse_b"],
                "dRMSE": bs["diff"], "95% CI": fmt_ci(bs["ci_diff"]), "p (Wilcoxon)": fmt_p(bs["wilcoxon_p"])})
    save_table(pd.DataFrame(sig), "table5d_longitudinal_significance", align="p{4.2cm}rrrlr")
    # drift
    dr = pd.read_csv(P / "drift_metrics.csv")
    save_table(dr[dr["City"] == "All cities"].drop(columns=["City"]).assign(Year=lambda x: x.Year.astype(str),
               **{"KS p": lambda x: x["KS p"].map(fmt_p)}), "table5b_drift_all_cities")
    dr.to_csv(TABLES_DIR / "drift_metrics_by_city.csv", index=False)
    lam = pd.read_csv(P / "adaptive_lambda_selection.csv")
    lam.to_csv(TABLES_DIR / "adaptive_lambda_selection.csv", index=False)
    # 2026 forecast summary per city
    f26 = lh[lh["year"] == 2026]
    s = f26.groupby("City").agg(**{"Mean forecast": ("pred_prior", "mean"), "Max forecast": ("pred_prior", "max"),
                                   "Mean PI low": ("pi_lo", "mean"), "Mean PI high": ("pi_hi", "mean"),
                                   "Mean PI width": ("pi_hi", "mean")}).reset_index()
    s["Mean PI width"] = s["Mean PI width"] - s["Mean PI low"]
    p25 = d[d["Year"] == d["Year"].max()].groupby("City")["pm25_obs"].mean().rename("2025 observed mean")
    s = s.merge(p25.reset_index(), on="City", how="left")
    save_table(s, "table5c_forecast_2026_by_city")


def table5e():
    """Post-hoc diagnostic (not used for any model choice): per-city RMSE by
    test year and strategy, and pooled RMSE with and without the city whose
    record fails the data-quality screen in table1c."""
    if not exists("preds_longitudinal.pkl"):
        return
    d = pd.read_pickle(P / "preds_longitudinal.pkl")
    d = d[d["is_imputed"] == 0]
    flagged = []
    if (TABLES_DIR / "table1c_data_quality.csv").exists():
        q = pd.read_csv(TABLES_DIR / "table1c_data_quality.csv")
        flagged = sorted(q["City"].unique().tolist())
    rows = []
    for Y, gy in d.groupby("Year"):
        for c, gc in gy.groupby("City"):
            r = {"Year": str(Y), "City": c, "N": str(int((gc.strategy == "Static").sum()))}
            for s, g in gc.groupby("strategy"):
                r[s] = rmse(g.pm25_obs, g.pred)
            rows.append(r)
        for label, sub in (("All cities", gy), ("All except " + " and ".join(flagged) if flagged else "All except flagged", gy[~gy.City.isin(flagged)])):
            r = {"Year": str(Y), "City": label, "N": str(int((sub.strategy == "Static").sum()))}
            for s, g in sub.groupby("strategy"):
                r[s] = rmse(g.pm25_obs, g.pred)
            rows.append(r)
    t = pd.DataFrame(rows)[["Year", "City", "N", "Static", "Walk-forward", "Adaptive"]]
    save_table(t, "table5e_longitudinal_by_city")


def data_quality():
    """Rule-based screen of the observed series (applied to every city and
    season, 2019-2025): (i) the longest run of identical daily values above
    300, a sign of a saturated or stuck sensor; (ii) the October-February
    (low-season) mean against the same city's 2019-2022 low-season mean.
    A city-season is listed when the run is >= 3 days or the ratio is >= 2."""
    panel = pd.read_csv(P / "za_pm25_2019_2025.csv", parse_dates=["Date"])
    o = panel[(panel["is_imputed"] == 0) & panel["pm25_obs"].notna()].copy()
    o["season"] = np.where(o.Date.dt.month >= 10, o.Date.dt.year, o.Date.dt.year - 1)
    o = o[o.Date.dt.month.isin([10, 11, 12, 1, 2])]
    dev = o[(o.season >= 2019) & (o.season <= 2021)].groupby("City")["pm25_obs"].mean()
    rows = []
    for (c, s), g in o.groupby(["City", "season"]):
        v = g["pm25_obs"].values
        ratio = g["pm25_obs"].mean() / dev.get(c, np.nan)
        rows.append({"City": c, "Season": f"{s}-{(s + 1) % 100:02d}", "Low-season mean": g["pm25_obs"].mean(),
                     "Dev low-season mean": dev.get(c, np.nan), "Ratio": ratio,
                     "Median readings/day": g["pm25_count"].median(), "Days >300": int((v > 300).sum())})
    q = pd.DataFrame(rows)
    # stuck-value runs over the whole year (not only the low season)
    allo = panel[(panel["is_imputed"] == 0) & panel["pm25_obs"].notna()].sort_values(["City", "Date"])
    runs = []
    for c, g in allo.groupby("City"):
        v, dts = g["pm25_obs"].values, g["Date"].values
        run = 1
        for i in range(1, len(v)):
            same = v[i] == v[i - 1] and v[i] > 300 and (dts[i] - dts[i - 1]) == np.timedelta64(1, "D")
            run = run + 1 if same else 1
            if same and run >= 3:
                runs.append({"City": c, "Value": v[i], "End": pd.Timestamp(dts[i]), "Run": run})
    rr = pd.DataFrame(runs, columns=["City", "Value", "End", "Run"])
    if len(rr):
        rr = rr.loc[rr.groupby(["City", "Value"])["Run"].idxmax()]
    flag_ratio = q[q["Ratio"] >= 2.0]
    out = flag_ratio.copy()
    out["Stuck run (days, value)"] = "--"
    for _, r in rr.iterrows():
        s = r["End"].year if r["End"].month >= 10 else r["End"].year - 1
        lab = f"{s}-{(s + 1) % 100:02d}"
        txt = f"{int(r['Run'])} d at {r['Value']:.0f} (to {r['End']:%Y-%m-%d})"
        hit = (out["City"] == r["City"])
        if hit.any():
            out.loc[hit, "Stuck run (days, value)"] = txt
        else:
            out = pd.concat([out, pd.DataFrame([{"City": r["City"], "Season": lab, "Stuck run (days, value)": txt}])])
    out = out.sort_values(["City", "Season"]).reset_index(drop=True)
    save_table(out, "table1c_data_quality", align="llrrrrrp{3.4cm}")
    q.to_csv(TABLES_DIR / "data_quality_all_city_seasons.csv", index=False)


def table6():
    if not exists("preds_multihorizon.pkl"):
        return
    m = pd.read_pickle(P / "preds_multihorizon.pkl")
    # common evaluation set: observed target and an available origin value for persistence
    m = m[(m["t_imputed"] == 0) & m["y_obs"].notna() & m["pm_lag1"].notna()]
    rows = []
    for h, g in m.groupby("h"):
        im = interval_metrics(g.y_obs, g.pi_lo, g.pi_hi)
        r_m, r_p = rmse(g.y_obs, g.pred), rmse(g.y_obs, g.pm_lag1)
        rows.append({"h (days)": str(h), "RMSE": r_m, "MAE": mae(g.y_obs, g.pred),
                     "Pers. RMSE": r_p, "Skill %": 100 * (1 - r_m / r_p),
                     "PICP %": im["PICP"], "MPIW": im["MPIW"], "N": str(len(g))})
    save_table(pd.DataFrame(rows), "table6_multihorizon_conformal")


def table7():
    if not exists("classification_results.csv"):
        return
    c = pd.read_csv(P / "classification_results.csv")
    c.to_csv(TABLES_DIR / "classification_results_full.csv", index=False)
    splits = c["Split"].unique().tolist()
    main_split = splits[-1]
    a = c[(c["Scheme"] == "AQI6") & (c["Split"] == main_split)]
    rows = []
    short = {"Unweighted": "Unw", "Balanced": "Bal", "SMOTE": "SMOTE"}
    for h in ("t+1", "t+3"):
        for m in ["Persistence", "LogReg", "SVM", "KNN", "DT", "RF", "CatBoost", "XGBoost", "LightGBM"]:
            r = {"Model": m, "Horizon": h}
            for s_, k in short.items():
                imb = "-" if m == "Persistence" else s_
                g = a[(a["Model"] == m) & (a["Horizon"] == h) & (a["Imbalance"] == imb)]
                show = len(g) and (m != "Persistence" or k == "Unw")
                r[f"F1 {k}"] = float(g["Macro F1"].iloc[0]) if show else np.nan
            g = a[(a["Model"] == m) & (a["Horizon"] == h) & (a["Imbalance"].isin(["Balanced", "-"]))]
            r["BalAcc Bal"] = float(g["Balanced Acc"].iloc[0]) if len(g) else np.nan
            r["Rec>100 Bal"] = float(g["Event recall (>100)"].iloc[0]) if len(g) else np.nan
            rows.append(r)
    t = pd.DataFrame(rows)
    save_table(t, "table7_leakfree_aqi_classification")
    b = c[(c["Scheme"] != "AQI6") & (c["Imbalance"].isin(["Balanced", "-"]))]
    b = b[["Split", "Horizon", "Scheme", "Model", "Accuracy", "Balanced Acc", "Macro F1", "ROC-AUC", "PR-AUC",
           "Event recall (>100)", "Event precision (>100)"]]
    save_table(b, "table7b_risk_tiers_and_alert")
    other = c[(c["Scheme"] == "AQI6") & (c["Split"] != main_split)]
    if len(other):
        save_table(other[["Split", "Horizon", "Model", "Imbalance", "Accuracy", "Balanced Acc", "Macro F1",
                          "Event recall (>100)"]], "table7c_aqi6_second_split")


def supplementary():
    if exists("error_regimes_2022.csv"):
        e = pd.read_csv(P / "error_regimes_2022.csv")
        e["N"] = e["N"].astype(str)
        save_table(e, "table8_error_regimes_2022")
    if exists("shap_group_share.csv"):
        save_table(pd.read_csv(P / "shap_group_share.csv"), "table9_shap_group_share", float_fmt="{:.1f}")
    if exists("shap_importance.csv"):
        pd.read_csv(P / "shap_importance.csv").to_csv(TABLES_DIR / "shap_importance.csv", index=False)
    if exists("locked_config.json"):
        cfg = json.loads((P / "locked_config.json").read_text())
        pd.DataFrame([cfg]).to_csv(TABLES_DIR / "locked_config.csv", index=False)
    st = json.loads((P / "data_status.json").read_text())
    pd.DataFrame([{"source": st["source"], "years_with_raw": " ".join(map(str, st.get("years_with_raw", []))),
                   "has_longitudinal": st.get("has_longitudinal"), "has_2026": st.get("has_2026"),
                   "za_rows_2019_2022": st.get("za_rows_2019_2022")}]).to_csv(TABLES_DIR / "data_status.csv", index=False)
    inv = TABLES_DIR / "za_species_inventory.csv"
    if exists("co_pollutant_coverage.csv"):
        pass
    panel = pd.read_csv(P / "za_pm25_2019_2025.csv")
    sp = panel[(panel.in_span == 1)]
    cov = pd.DataFrame([{"Pollutant": c, "Coverage of PM2.5 span rows %": 100 * sp[c].notna().mean()}
                        for c in ("pm10", "no2", "so2", "o3", "co")])
    cov.to_csv(TABLES_DIR / "co_pollutant_coverage.csv", index=False)


def run():
    for fn in (table1, data_quality, table2, table3, table4, table5, table5e, table6, table7, supplementary):
        try:
            fn()
            print(f"  built {fn.__name__}")
        except FileNotFoundError as e:
            print(f"  {fn.__name__}: skipped ({e})")


if __name__ == "__main__":
    run()
