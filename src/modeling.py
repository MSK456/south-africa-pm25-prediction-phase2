"""Shared model factory with strictly nested (inner, chronological) validation.

Early stopping never sees a test set: the last ``INNER_VAL_DAYS`` dates of the
training window form an inner validation split that selects the number of
boosting rounds; the model is then refit on the whole training window with
that number of rounds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from config import (CATBOOST_PARAMS, EARLY_STOPPING_ROUNDS, INNER_VAL_DAYS,
                    LGBM_PARAMS, RF_PARAMS, RIDGE_ALPHA, SEED, XGB_PARAMS, mae, rmse)

GBDTS = ["CatBoost", "XGBoost", "LightGBM"]


def inner_split_mask(dates: pd.Series, days: int = INNER_VAL_DAYS) -> np.ndarray:
    d = pd.to_datetime(dates)
    cutoff = d.max() - pd.Timedelta(days=days)
    return (d > cutoff).values


def _gbdt(name: str, n_iter: int | None = None, quantile: float | None = None):
    if name == "CatBoost":
        p = dict(CATBOOST_PARAMS)
        if n_iter:
            p["iterations"] = n_iter
        if quantile is not None:
            p["loss_function"] = f"Quantile:alpha={quantile}"
        return CatBoostRegressor(**p)
    if name == "XGBoost":
        p = dict(XGB_PARAMS)
        if n_iter:
            p["n_estimators"] = n_iter
        if quantile is not None:
            p.update(objective="reg:quantileerror", quantile_alpha=quantile)
        return XGBRegressor(**p)
    if name == "LightGBM":
        p = dict(LGBM_PARAMS)
        if n_iter:
            p["n_estimators"] = n_iter
        if quantile is not None:
            p.update(objective="quantile", alpha=quantile)
        return LGBMRegressor(**p)
    raise ValueError(name)


def _fit_es(name, model, Xa, ya, wa, Xv, yv, wv):
    if name == "CatBoost":
        model.fit(Xa, ya, sample_weight=wa, eval_set=(Xv, yv),
                  early_stopping_rounds=EARLY_STOPPING_ROUNDS, verbose=False)
        return max(int(model.get_best_iteration()) + 1, 10)
    if name == "XGBoost":
        model.set_params(early_stopping_rounds=EARLY_STOPPING_ROUNDS)
        model.fit(Xa, ya, sample_weight=wa, eval_set=[(Xv, yv)],
                  sample_weight_eval_set=[wv] if wv is not None else None, verbose=False)
        return max(int(model.best_iteration) + 1, 10)
    model.fit(Xa, ya, sample_weight=wa, eval_set=[(Xv, yv)], eval_sample_weight=[wv] if wv is not None else None,
              callbacks=[early_stopping(EARLY_STOPPING_ROUNDS, verbose=False), log_evaluation(0)])
    return max(int(model.best_iteration_ or model.n_estimators), 10)


def fit_model(name: str, X: pd.DataFrame, y, dates, weights=None, quantile: float | None = None,
              refit: bool = True):
    """Fit ``name`` with inner-validation early stopping, then refit on all rows."""
    y = np.asarray(y, dtype=float)
    w = None if weights is None else np.asarray(weights, dtype=float)
    if name == "Ridge":
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
        m.fit(X, y, ridge__sample_weight=w)
        return m
    if name == "RF":
        m = make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(**RF_PARAMS))
        m.fit(X, y, randomforestregressor__sample_weight=w)
        return m
    val = inner_split_mask(dates)
    if val.sum() < 30 or (~val).sum() < 100:
        val = np.zeros(len(y), bool)
        val[-max(int(0.15 * len(y)), 1):] = True
    model = _gbdt(name, quantile=quantile)
    n_best = _fit_es(name, model, X[~val], y[~val], None if w is None else w[~val],
                     X[val], y[val], None if w is None else w[val])
    if not refit:
        return model
    final = _gbdt(name, n_iter=n_best, quantile=quantile)
    if name == "XGBoost":
        final.set_params(early_stopping_rounds=None)
    final.fit(X, y, sample_weight=w, **({"verbose": False} if name != "LightGBM" else {}))
    final.n_best_ = n_best
    return final


def predict(model, X) -> np.ndarray:
    return np.asarray(model.predict(X), dtype=float)


def score(y, p) -> dict:
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    ok = ~np.isnan(y) & ~np.isnan(p)
    y, p = y[ok], p[ok]
    ss = np.sum((y - y.mean()) ** 2)
    return {"RMSE": rmse(y, p), "MAE": mae(y, p),
            "R2": float(1 - np.sum((y - p) ** 2) / ss) if ss > 0 else np.nan, "N": int(ok.sum())}


def recency_weights(dates, ref_end, lam: float) -> np.ndarray:
    """w = exp(-lam * age_in_years) with age measured from ``ref_end``."""
    age = (pd.Timestamp(ref_end) - pd.to_datetime(dates)).dt.days.values / 365.25
    return np.exp(-lam * np.clip(age, 0, None))


def rng(seed: int = SEED) -> np.random.Generator:
    return np.random.default_rng(seed)
