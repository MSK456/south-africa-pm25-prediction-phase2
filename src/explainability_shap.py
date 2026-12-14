"""TreeSHAP explanations, regional driver comparison and residual diagnostics.

The explained model is the locked configuration (best GBDT + feature set on
the 2022 hold-out), refit on 2019-2021 observed rows; SHAP values are
computed on the observed 2022 test rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from config import PROCESSED_DIR, rmse, set_global_seed
from features_multimodal import F1, F2, F3, F4, F5, FEATURE_SETS
from modeling import fit_model, predict
from train_longitudinal_2023_2026 import locked_config


def group_of(col: str) -> str:
    for name, cols in (("F5 co-pollutants", F5), ("F4 spatial/IDW", ["idw_pm25_lag1", "idw_pm25_roll7", "Lat", "Long", "dist_to_coast_km"]),
                       ("F3 meteorology", F3), ("F2 short-term PM", F2), ("F1 calendar/annual", F1)):
        if col in cols:
            return name
    return "other"


def run() -> None:
    set_global_seed()
    cfg = locked_config()
    cols = FEATURE_SETS[cfg["featureset"]]
    f = pd.read_pickle(PROCESSED_DIR / "features_monitored.pkl")
    f = f[f["in_span"] == 1]
    tr = f[(f["Date"] < "2022-01-01") & (f["is_imputed"] == 0)]
    te = f[(f["Date"] >= "2022-01-01") & (f["Date"] <= "2022-12-31") & (f["is_imputed"] == 0)].copy()
    m = fit_model(cfg["model"], tr[cols], tr["pm25_obs_w"], tr["Date"])
    te["pred"] = predict(m, te[cols])
    expl = shap.TreeExplainer(m)
    sv = np.asarray(expl.shap_values(te[cols]))
    np.savez_compressed(PROCESSED_DIR / "shap_values_2022.npz", shap=sv, X=te[cols].to_numpy(dtype=float),
                        cols=np.array(cols), region=te["region"].to_numpy(), city=te["City"].to_numpy())
    imp = pd.DataFrame({"feature": cols, "mean_abs_shap": np.abs(sv).mean(0)})
    imp["group"] = imp["feature"].map(group_of)
    for reg in ("Highveld", "Coastal"):
        sel = (te["region"] == reg).values
        imp[f"mean_abs_shap_{reg}"] = np.abs(sv[sel]).mean(0) if sel.any() else np.nan
    imp = imp.sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(PROCESSED_DIR / "shap_importance.csv", index=False)
    grp = imp.groupby("group")[["mean_abs_shap", "mean_abs_shap_Highveld", "mean_abs_shap_Coastal"]].sum()
    (grp / grp.sum() * 100).reset_index().to_csv(PROCESSED_DIR / "shap_group_share.csv", index=False)
    print(imp.head(12).round(3).to_string(index=False))

    # residual diagnostics / error-regime decomposition
    te["resid"] = te["pred"] - te["pm25_obs"]
    te["regime"] = pd.cut(te["pm25_obs"], [-np.inf, 50, 100, 150, np.inf],
                          labels=["0-50", "51-100", "101-150", ">150"], right=True)
    rows = []
    for key, g in list(te.groupby("regime", observed=True)) + [("All", te)]:
        rows.append({"Regime": key, "N": len(g), "Share %": 100 * len(g) / len(te),
                     "RMSE": rmse(g["pm25_obs"], g["pred"]), "Bias": g["resid"].mean(),
                     "Share of SSE %": 100 * (g["resid"] ** 2).sum() / (te["resid"] ** 2).sum()})
    pd.DataFrame(rows).to_csv(PROCESSED_DIR / "error_regimes_2022.csv", index=False)
    te[["City", "Date", "region", "month", "pm25_obs", "pred", "resid"]].to_csv(
        PROCESSED_DIR / "residuals_2022.csv", index=False)


if __name__ == "__main__":
    run()
