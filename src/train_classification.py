"""RQ3: leakage-free next-day (t+1) and 3-day (t+3) AQI risk classification.

The label is AQI_Class(PM2.5(t+h)); the inputs are only what is observed at
the end of day t (own lags ending at t, weather of day t, IDW neighbours at
t, geography) plus target-day calendar and climatological weather priors
(the same design as the direct forecasting module). Same-day PM2.5 of the
target day is never an input, which removes Phase 1's lookup leakage.
Readings above 500 (sensor sentinels) are excluded from the labels.

Splits: train on targets <= 2021 / test 2022, and train <= 2022 / test
2023-2025 (if the post-2022 WAQI files are present).
Imbalance strategies (applied inside the training split only): unweighted,
balanced class weights, and in-fold SMOTE (minority classes raised to 25% of
the majority class). Label schemes: 6-class AQI, 4-tier risk, binary alert
(PM2.5 AQI > 100).
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from config import (ALERT_THRESHOLD, AQI_BINS, OUTLIER_THRESHOLD, PROCESSED_DIR,
                    SEED, set_global_seed)
from features_multimodal import load_weather
from train_forecasting import DIRECT_FEATS, direct_dataset

MODELS = ["Persistence", "LogReg", "SVM", "KNN", "DT", "RF", "CatBoost", "XGBoost", "LightGBM"]
STRATEGIES = ["Unweighted", "Balanced", "SMOTE"]
CM_MODEL = "LightGBM"     # fixed in advance for the confusion-matrix figure


def to_class(y, scheme):
    c = np.digitize(np.asarray(y, float), AQI_BINS[1:-1])      # 0..5
    if scheme == "AQI6":
        return c
    if scheme == "Risk4":
        return np.minimum(c, 3)
    return (np.asarray(y, float) > ALERT_THRESHOLD).astype(int)


def base_estimator(name, n_classes):
    if name == "LogReg":
        return LogisticRegression(max_iter=3000, random_state=SEED)
    if name == "SVM":
        return SVC(kernel="rbf", C=1.0, gamma="scale", random_state=SEED)
    if name == "KNN":
        return KNeighborsClassifier(n_neighbors=15)
    if name == "DT":
        return DecisionTreeClassifier(max_depth=8, min_samples_leaf=10, random_state=SEED)
    if name == "RF":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=4)
    if name == "CatBoost":
        return CatBoostClassifier(iterations=500, learning_rate=0.08, depth=6, random_seed=SEED,
                                  verbose=False, thread_count=4, allow_writing_files=False)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8,
                             colsample_bytree=0.8, random_state=SEED, n_jobs=4, tree_method="hist")
    if name == "LightGBM":
        return LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, random_state=SEED,
                              n_jobs=4, verbose=-1, deterministic=True, force_row_wise=True)
    raise ValueError(name)


def smote_strategy(y):
    counts = pd.Series(y).value_counts()
    target = int(0.25 * counts.max())
    return {int(k): max(int(v), target) for k, v in counts.items() if v >= 2 and v < target}


def fit_predict(name, strategy, Xtr, ytr, Xte):
    """Returns (pred labels, score matrix [n, K] over encoder classes)."""
    enc = LabelEncoder().fit(ytr)
    yt = enc.transform(ytr)
    K = len(enc.classes_)
    est = base_estimator(name, K)
    if strategy == "Balanced":
        if name in ("LogReg", "SVM", "DT", "RF"):
            est.set_params(class_weight="balanced")
    steps = [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]
    if strategy == "SMOTE":
        strat = smote_strategy(yt)
        if strat:
            kmin = min(int(pd.Series(yt).value_counts()[list(strat)].min()) - 1, 5)
            steps.append(("smote", SMOTE(sampling_strategy=strat, k_neighbors=max(kmin, 1), random_state=SEED)))
        pipe = ImbPipeline(steps + [("clf", est)])
    else:
        pipe = Pipeline(steps + [("clf", est)])
    fit_kw = {}
    if strategy == "Balanced" and name in ("CatBoost", "XGBoost", "LightGBM"):
        fit_kw["clf__sample_weight"] = compute_sample_weight("balanced", yt)
    pipe.fit(Xtr, yt, **fit_kw)
    if hasattr(pipe, "predict_proba") and name != "SVM":
        scores = pipe.predict_proba(Xte)
    else:
        d = pipe.decision_function(Xte)
        if d.ndim == 1:
            p1 = 1 / (1 + np.exp(-d))
            scores = np.column_stack([1 - p1, p1])
        else:
            e = np.exp(d - d.max(1, keepdims=True))
            scores = e / e.sum(1, keepdims=True)
    pred = enc.inverse_transform(np.asarray(scores).argmax(1))
    full = np.zeros((len(Xte), 6))
    full[:, enc.classes_] = scores
    return pred, full


def metrics(y, pred, scores, scheme):
    labels = sorted(set(np.unique(y)) | set(np.unique(pred)))
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=labels, average="macro", zero_division=0)
    out = {"Accuracy": accuracy_score(y, pred) * 100, "Balanced Acc": balanced_accuracy_score(y, pred) * 100,
           "Macro P": p, "Macro R": r, "Macro F1": f}
    present = [c for c in np.unique(y) if 0 < (y == c).sum() < len(y)]
    try:
        if scheme == "Alert":
            out["ROC-AUC"] = roc_auc_score(y, scores[:, 1])
            out["PR-AUC"] = average_precision_score(y, scores[:, 1])
        else:
            out["ROC-AUC"] = float(np.mean([roc_auc_score(y == c, scores[:, c]) for c in present]))
            out["PR-AUC"] = float(np.mean([average_precision_score(y == c, scores[:, c]) for c in present]))
    except ValueError:
        out["ROC-AUC"] = out["PR-AUC"] = np.nan
    # hazardous-event recall: true AQI > 100 (USG or worse) predicted as > 100
    ev_true = (y >= 2) if scheme != "Alert" else (y == 1)
    ev_pred = (pred >= 2) if scheme != "Alert" else (pred == 1)
    out["Event recall (>100)"] = float(ev_pred[ev_true].mean() * 100) if ev_true.any() else np.nan
    out["Event precision (>100)"] = float(ev_true[ev_pred].mean() * 100) if ev_pred.any() else np.nan
    return out


def run() -> None:
    set_global_seed()
    status = json.loads((PROCESSED_DIR / "data_status.json").read_text())
    feats = pd.read_pickle(PROCESSED_DIR / "features_monitored.pkl")
    weather = load_weather()
    splits = [("Train<=2021 / Test 2022", "2022-01-01", "2022-12-31")]
    if status.get("has_longitudinal"):
        splits.append(("Train<=2022 / Test 2023-2025", "2023-01-01", "2025-12-31"))
    rows, cms, counts, t0 = [], [], [], time.time()
    for split, t_start, t_end in splits:
        prior_years = list(range(2019, int(t_start[:4])))
        for h in (1, 3):
            d = direct_dataset(feats[feats["Date"] <= t_end], weather, h, prior_years)
            d = d[(d["t_imputed"] == 0) & (d["y_obs"] <= OUTLIER_THRESHOLD)]
            tr = d[d["tdate"] < t_start]
            te = d[(d["origin"] >= t_start) & (d["tdate"] <= t_end)]
            for scheme in ("AQI6", "Risk4", "Alert"):
                ytr, yte = to_class(tr["y_obs"], scheme), to_class(te["y_obs"], scheme)
                full_grid = scheme == "AQI6"
                for name in MODELS:
                    if not full_grid and name not in ("Persistence", "LogReg", "RF", "CatBoost", "LightGBM"):
                        continue
                    strategies = ["-"] if name == "Persistence" else (
                        STRATEGIES if full_grid else ["Unweighted", "Balanced"])
                    for strat in strategies:
                        if strat == "Balanced" and name == "KNN":
                            continue            # KNN has no class weighting
                        if name == "Persistence":
                            pred = to_class(te["pm_lag1"].fillna(te["roll7_mean"]).fillna(0), scheme)
                            scores = np.eye(6)[pred]
                        else:
                            pred, scores = fit_predict(name, strat, tr[DIRECT_FEATS], ytr, te[DIRECT_FEATS])
                        m = metrics(yte, pred, scores, scheme)
                        rows.append({"Split": split, "Horizon": f"t+{h}", "Scheme": scheme, "Model": name,
                                     "Imbalance": strat, "N train": len(tr), "N test": len(te), **m})
                        if scheme == "AQI6" and (name == CM_MODEL or name == "Persistence"):
                            cms.append({"Split": split, "Horizon": f"t+{h}", "Model": name, "Imbalance": strat,
                                        "cm": confusion_matrix(yte, pred, labels=list(range(6))).tolist()})
                print(f"  {split} t+{h} {scheme}: done ({time.time()-t0:.0f}s)")
            part = np.where(d["tdate"] < t_start, "train", np.where(d["origin"] >= t_start, "test", "gap"))
            cnt = pd.DataFrame({"part": part, "cls": to_class(d["y_obs"], "AQI6")}).value_counts().rename("count").reset_index()
            counts.append(cnt.assign(Split=split, Horizon=f"t+{h}"))
    pd.DataFrame(rows).to_csv(PROCESSED_DIR / "classification_results.csv", index=False)
    pd.concat(counts).to_csv(PROCESSED_DIR / "classification_class_counts.csv", index=False)
    (PROCESSED_DIR / "classification_confusion.json").write_text(json.dumps(cms))
    print(f"  classification total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    run()
