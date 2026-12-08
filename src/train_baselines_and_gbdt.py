"""RQ1 (temporal enrichment) and RQ2 (spatial generalization) experiments.

1. Leakage audit: Phase 1 pipeline replica vs. causal fixes (2022 date split).
2. Temporal benchmark on the 2022 hold-out (train 2019-2021): naive
   baselines, Ridge, RF and three GBDTs, plus F1 -> F5 feature ablations and
   a raw-vs-winsorized outlier ablation.
3. Leave-one-city-out (12 folds, 2019-2022) with coordinates-only (Phase 1),
   +F3 weather and +F3+F4 (weather + leak-free IDW) feature sets.
4. 2022 daily estimates for the six unmonitored municipalities.
Predictions are written to data/processed/ for the statistics module.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from xgboost import XGBRegressor

from config import (MONITORED_CITIES, PHASE1_CATBOOST_PARAMS, PHASE1_DIR,
                    PHASE1_XGB_PARAMS, PROCESSED_DIR, TABLES_DIR,
                    UNMONITORED_CITIES, rmse, save_table, set_global_seed)
from features_multimodal import (CAL_FEATS, F1, FEATURE_SETS, SPATIAL_SETS,
                                 build_monitored_frame, build_target_frame,
                                 load_meta, load_panel, load_weather)
from modeling import GBDTS, fit_model, predict, score

TEST_START, TEST_END = "2022-01-01", "2022-12-31"
MAIN_SET = "F1+F2+F3+F4"


def truth_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["y_obs"] = df["pm25_obs"]                                  # unclipped observed truth
    df["y_all"] = df["pm25_obs"].fillna(df["pm25_filled"])        # all span rows
    return df


def has_copollutants(df) -> bool:
    return df[["pm10_lag1", "no2_lag1"]].notna().mean().max() > 0.2


# ---------------------------------------------------------------------------
# 1. Phase 1 replica and leakage fixes
# ---------------------------------------------------------------------------
def phase1_mean_imputed(panel: pd.DataFrame) -> pd.DataFrame:
    """Re-create Phase 1 preprocessing on 2019-2022: each city reindexed between
    its first and last observation, gaps filled with the full-period mean."""
    p = panel[panel["Date"] <= TEST_END].copy()
    out = []
    for city, g in p.groupby("City"):
        obs = g[g["pm25_obs"].notna()]
        if obs.empty:
            continue
        g = g[(g["Date"] >= obs["Date"].min()) & (g["Date"] <= obs["Date"].max())].copy()
        g["y_p1"] = g["pm25_obs"].fillna(obs["pm25_obs"].mean())
        g["p1_imputed"] = g["pm25_obs"].isna().astype(int)
        out.append(g)
    df = pd.concat(out).sort_values(["City", "Date"])
    from features_multimodal import add_calendar
    df = add_calendar(df)
    for k, name in ((364, "lag364"), (728, "lag728"), (1092, "lag1092")):
        df[name] = df.groupby("City")["y_p1"].shift(k)
    return df


def leakage_audit(panel: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    print("\n--- Leakage audit (Table 2) ---")
    rows = []
    p1 = phase1_mean_imputed(panel)
    tr, te = p1[p1["Date"] < TEST_START], p1[p1["Date"] >= TEST_START]
    obs_te = te["p1_imputed"] == 0

    def add(variant, model, pred, y_all, y_obs, obs_mask):
        rows.append({"Variant": variant, "Model": model,
                     "RMSE (all rows)": rmse(y_all, pred), "N all": len(y_all),
                     "RMSE (observed)": rmse(y_obs[obs_mask], pred[obs_mask]),
                     "N observed": int(obs_mask.sum())})

    for model_name in ("CatBoost", "XGBoost"):
        # (a) Phase 1 exactly: mean imputation + early stopping on the test set
        if model_name == "CatBoost":
            m = CatBoostRegressor(**PHASE1_CATBOOST_PARAMS)
            m.fit(tr[F1], tr["y_p1"], eval_set=(te[F1], te["y_p1"]), early_stopping_rounds=100, verbose=False)
        else:
            m = XGBRegressor(**PHASE1_XGB_PARAMS, early_stopping_rounds=50)
            m.fit(tr[F1], tr["y_p1"], eval_set=[(te[F1], te["y_p1"])], verbose=False)
        pa = m.predict(te[F1])
        add("(a) Phase 1 replica: mean impute + test early stopping", model_name, pa,
            te["y_p1"].values, te["pm25_obs"].values, obs_te.values)
        # (b) fix early stopping (inner validation inside training years)
        if model_name == "CatBoost":
            m = CatBoostRegressor(**PHASE1_CATBOOST_PARAMS)
        else:
            m = XGBRegressor(**PHASE1_XGB_PARAMS, early_stopping_rounds=50)
        inner = tr["Date"] >= "2021-07-05"
        if model_name == "CatBoost":
            m.fit(tr.loc[~inner, F1], tr.loc[~inner, "y_p1"], eval_set=(tr.loc[inner, F1], tr.loc[inner, "y_p1"]),
                  early_stopping_rounds=100, verbose=False)
        else:
            m.fit(tr.loc[~inner, F1], tr.loc[~inner, "y_p1"], eval_set=[(tr.loc[inner, F1], tr.loc[inner, "y_p1"])], verbose=False)
        pb = m.predict(te[F1])
        add("(b) + inner-validation early stopping", model_name, pb,
            te["y_p1"].values, te["pm25_obs"].values, obs_te.values)

    # (c)/(d) causal imputation, observed-only training targets, F1 features
    f = truth_columns(feats[(feats["in_span"] == 1) & (feats["Date"] <= TEST_END)])
    f = f.rename(columns={"lag364": "lag364", "lag728": "lag728", "lag1092": "lag1092"})
    trc = f[(f["Date"] < TEST_START) & (f["is_imputed"] == 0)]
    tec = f[f["Date"] >= TEST_START]
    obs_c = (tec["is_imputed"] == 0).values
    for model_name in ("CatBoost", "XGBoost"):
        for variant, target in (("(c) + causal imputation (raw target)", "pm25_obs"),
                                ("(d) + winsorized target (>500 clipped)", "pm25_obs_w")):
            m = fit_model(model_name, trc[F1], trc[target], trc["Date"])
            pc = predict(m, tec[F1])
            add(variant, model_name, pc, tec["y_all"].values, tec["y_obs"].values, obs_c)
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    return out


# ---------------------------------------------------------------------------
# 2. Temporal benchmark + ablations on 2022
# ---------------------------------------------------------------------------
def temporal_benchmark(feats: pd.DataFrame) -> pd.DataFrame:
    print("\n--- Temporal benchmark, train 2019-2021, test 2022 ---")
    f = truth_columns(feats[(feats["in_span"] == 1) & (feats["Date"] <= TEST_END)])
    tr = f[(f["Date"] < TEST_START) & (f["is_imputed"] == 0)].copy()
    te = f[f["Date"] >= TEST_START].copy()
    keep = ["City", "Date", "y_obs", "y_all", "is_imputed", "region"]
    preds = []

    def store(model, fset, p, variant="winsorized"):
        d = te[keep].copy()
        d["model"], d["featureset"], d["target_variant"], d["pred"] = model, fset, variant, p
        preds.append(d)

    # naive baselines
    store("Persistence", "-", te["pm_lag1"].values)
    store("Seasonal naive (7 d)", "-", te["pm_lag7"].values)
    clim = tr.groupby(["City", "month"])["pm25_obs_w"].median().rename("clim").reset_index()
    store("Climatology", "-", te.merge(clim, on=["City", "month"], how="left")["clim"].values)

    sets = dict(FEATURE_SETS)
    if not has_copollutants(f):
        sets.pop("F1+F2+F3+F4+F5")
        print("  co-pollutants unavailable: skipping F5")
    for fset, cols in sets.items():
        models = GBDTS + (["Ridge", "RF"] if fset == MAIN_SET else [])
        for name in models:
            m = fit_model(name, tr[cols], tr["pm25_obs_w"], tr["Date"])
            p = predict(m, te[cols])
            store(name, fset, p)
            ok = te["is_imputed"] == 0
            print(f"  {fset:16s} {name:9s} RMSE obs={rmse(te.loc[ok,'y_obs'], p[ok.values]):7.3f}")
    # outlier ablation: raw (unclipped) training target with the main set
    for name in GBDTS:
        m = fit_model(name, tr[sets[MAIN_SET]], tr["pm25_obs"], tr["Date"])
        store(name, MAIN_SET, predict(m, te[sets[MAIN_SET]]), variant="raw")
    out = pd.concat(preds, ignore_index=True)
    out.to_pickle(PROCESSED_DIR / "preds_temporal_2022.pkl")
    return out


# ---------------------------------------------------------------------------
# 3. LOCO and 4. unmonitored cities
# ---------------------------------------------------------------------------
def loco(panel, weather, meta) -> pd.DataFrame:
    print("\n--- Leave-one-city-out (2019-2022) ---")
    dates = pd.date_range("2019-01-01", TEST_END, freq="D")
    p = panel[panel["Date"] <= TEST_END]
    span = p[p["in_span"] == 1][["City", "Date", "pm25_obs", "pm25_obs_w", "pm25_filled", "is_imputed"]]
    preds = []
    for held in MONITORED_CITIES:
        pool = [c for c in MONITORED_CITIES if c != held]
        fr = build_target_frame(MONITORED_CITIES, dates, p, weather, meta, pool)
        fr = fr.merge(span, on=["City", "Date"], how="inner")
        fr = truth_columns(fr)
        tr = fr[(fr["City"] != held) & (fr["is_imputed"] == 0)]
        te = fr[fr["City"] == held]
        for sname, cols in SPATIAL_SETS.items():
            for name in ("CatBoost", "LightGBM"):
                m = fit_model(name, tr[cols], tr["pm25_obs_w"], tr["Date"])
                d = te[["City", "Date", "y_obs", "y_all", "is_imputed", "region"]].copy()
                d["model"], d["featureset"], d["pred"] = name, sname, predict(m, te[cols])
                preds.append(d)
        # Phase 1 replica (coords, XGBoost Phase 1 params, early stopping on held-out city)
        cols = SPATIAL_SETS["Coords (Phase 1)"]
        m = XGBRegressor(**PHASE1_XGB_PARAMS, early_stopping_rounds=50)
        p1tr = fr[fr["City"] != held]
        m.fit(p1tr[cols], p1tr["y_all"], eval_set=[(te[cols], te["y_all"])], verbose=False)
        d = te[["City", "Date", "y_obs", "y_all", "is_imputed", "region"]].copy()
        d["model"], d["featureset"], d["pred"] = "XGBoost (Phase 1 replica)", "Coords (Phase 1)", m.predict(te[cols])
        preds.append(d)
        last = pd.concat(preds[-(2 * len(SPATIAL_SETS) + 1):])
        r = last[last["is_imputed"] == 0].groupby(["model", "featureset"]).apply(
            lambda g: rmse(g["y_obs"], g["pred"]), include_groups=False)
        print(f"  {held:15s} " + " | ".join(f"{k[0][:4]}/{k[1][:6]}={v:.1f}" for k, v in r.items()))
    out = pd.concat(preds, ignore_index=True)
    out.to_pickle(PROCESSED_DIR / "preds_loco.pkl")
    return out


def unmonitored(panel, weather, meta) -> pd.DataFrame:
    print("\n--- 2022 estimates for unmonitored municipalities ---")
    p = panel[panel["Date"] <= TEST_END]
    span = p[p["in_span"] == 1][["City", "Date", "pm25_obs", "pm25_obs_w", "pm25_filled", "is_imputed"]]
    tr_dates = pd.date_range("2019-01-01", TEST_END, freq="D")
    fr = build_target_frame(MONITORED_CITIES, tr_dates, p, weather, meta, MONITORED_CITIES)
    tr = fr.merge(span, on=["City", "Date"], how="inner")
    tr = tr[tr["is_imputed"] == 0]
    tgt = build_target_frame(list(UNMONITORED_CITIES), pd.date_range(TEST_START, TEST_END, freq="D"),
                             p, weather, meta, MONITORED_CITIES)
    out = []
    for sname in ("Coords (Phase 1)", "F3+F4 weather+IDW", "F3+F4 no coordinates"):
        cols = SPATIAL_SETS[sname]
        for name in ("CatBoost", "LightGBM"):
            m = fit_model(name, tr[cols], tr["pm25_obs_w"], tr["Date"])
            d = tgt[["City", "Date", "region"]].copy()
            d["model"], d["featureset"], d["pred"] = name, sname, predict(m, tgt[cols])
            out.append(d)
    out = pd.concat(out, ignore_index=True)
    out.to_pickle(PROCESSED_DIR / "preds_unmonitored_2022.pkl")
    print(out.groupby(["City", "model", "featureset"])["pred"].mean().unstack([1, 2]).round(2))
    return out


def run() -> None:
    set_global_seed()
    panel, weather, meta = load_panel(), load_weather(), load_meta()
    feats = build_monitored_frame(panel, weather, meta)
    feats.to_pickle(PROCESSED_DIR / "features_monitored.pkl")
    audit = leakage_audit(panel, feats)
    audit.to_csv(PROCESSED_DIR / "leakage_audit_raw.csv", index=False)
    temporal_benchmark(feats)
    loco(panel, weather, meta)
    unmonitored(panel, weather, meta)
    # Phase 1 reference numbers read from the frozen Phase 1 tables
    ref = {
        "datesplit_cb_rmse": float(pd.read_csv(PHASE1_DIR / "results/tables/datesplit_metrics.csv")
                                   .query("City == 'Overall'")["CatBoost RMSE"].iloc[0]),
        "loco_avg_rmse": float(pd.read_csv(PHASE1_DIR / "results/tables/loco_cv_rmse.csv")
                               .query("`Left-Out City` == 'Average'")["LOCO RMSE"].iloc[0]),
    }
    (PROCESSED_DIR / "phase1_reference.json").write_text(json.dumps(ref, indent=2))


if __name__ == "__main__":
    run()
