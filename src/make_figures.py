"""All IEEE figures (300 dpi; single column 3.5 in, double column 7.16 in; >= 8 pt).

Colour: three validated categorical slots (blue, orange, aqua) always in the
same order, plus marker / line-style redundancy so figures survive grayscale
printing. Magnitudes use a single-hue blue ramp. Every figure reads only
files written by the experiment modules.
"""
from __future__ import annotations

import json
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from config import (FIG_DPI, FIGURES_DIR, IEEE_DOUBLE_COL_IN, IEEE_SINGLE_COL_IN,
                    PAPER_FIG_DIR, PROCESSED_DIR, TABLES_DIR, rmse)

P = PROCESSED_DIR
C1, C2, C3 = "#257de0", "#f47230", "#00b894"          # categorical slots 1-3
GRAY, INK, INK2 = "#9a9a9a", "#191919", "#555555"
SEQ = "Blues"
REGION_STYLE = {"Highveld": (C1, "o"), "Coastal": (C2, "s"), "Inland lowland": (C3, "^")}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8, "font.family": "DejaVu Sans",
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e3e3e3",
    "grid.linewidth": 0.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "legend.frameon": False, "savefig.dpi": FIG_DPI, "lines.linewidth": 1.2,
})


def save(fig, name):
    fig.savefig(FIGURES_DIR / name, dpi=FIG_DPI, bbox_inches="tight", pad_inches=0.02)
    shutil.copy(FIGURES_DIR / name, PAPER_FIG_DIR / name)
    plt.close(fig)
    print(f"  saved {name}")


def top_legend(ax, ncol, **kw):
    """Legend in a row above the plotting area, clear of the data."""
    return ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol, borderaxespad=0.15,
                     handlelength=1.5, columnspacing=1.0, handletextpad=0.4, numpoints=1, **kw)


def ci_parse(s):
    a, b = s.strip("[]").split(",")
    return float(a), float(b)


# ---------------------------------------------------------------------------
def fig1_architecture():
    fig, ax = plt.subplots(figsize=(IEEE_DOUBLE_COL_IN, 2.95))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")
    LH = 2.75  # line height in data units at 8 pt

    def box(x, y, w, h, title, lines, fc="#eef4fc"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc=fc, ec=INK2, lw=0.7))
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=8, weight="bold", color=INK)
        yy = y + h - 1.6 - LH - 0.6
        for ln in lines:
            bold = ln.startswith("*")
            ax.text(x + w / 2, yy,
                    ln.lstrip("*"), ha="center", va="top", fontsize=8, color=INK,
                    weight="bold" if bold else "normal")
            yy -= LH if ln else LH * 0.45

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8,
                                     lw=0.8, color=INK2))

    X = [0.3, 24.4, 50.0, 74.6]            # box left edges
    W = [21.5, 23.0, 22.0, 25.2]           # widths (about one character per unit at 8 pt)
    box(X[0], 23.5, W[0], 20, "Data sources", ["WAQI city medians", "2019-2025 (+2026)",
                                               "ERA5 weather, BLH", "elevation, coastline"])
    box(X[0], 0.5, W[0], 20, "Causal cleaning", ["ffill up to 3 days", "past city-month",
                                                 "median", "is_imputed flag", "values > 500 flagged"])
    box(X[1], 0.5, W[1], 43, "Leak-free features", ["F1 calendar and", "annual lags", "",
                                                    "F2 short lags, rolling", "stats, EMA", "",
                                                    "F3 ERA5 weather, BLH,", "ventilation index", "",
                                                    "F4 terrain + leak-free", "IDW of other stations", "",
                                                    "F5 co-pollutants (t-1)"])
    box(X[2], 0.5, W[2], 43, "Models", ["Persistence, seasonal", "naive, climatology", "",
                                         "Ridge, Random Forest", "", "CatBoost, XGBoost,",
                                         "LightGBM with inner", "validation stopping", "",
                                         "ST-GNN: GRU and", "GCN or GAT on a", "distance graph"])
    box(X[3], 0.5, W[3], 43, "Evaluation", [
        "*RQ1 temporal", "train 2019-21, test 2022", "",
        "*RQ2 spatial", "12-fold LOCO, 6 towns", "",
        "*RQ3 AQI risk", "t+1 and t+3, imbalance", "",
        "*RQ4 longitudinal", "2023-25: static, walk-", "forward, adaptive, CQR", "",
        "*2026 forecast", "80% conformal intervals"])
    arrow(X[0] + W[0] / 2, 23.2, X[0] + W[0] / 2, 20.9)
    for k in range(3):
        y = (10, 33) if k == 0 else (22,)
        for yy in y:
            arrow(X[k] + W[k] + 0.4, yy, X[k + 1] - 0.4, yy)
    save(fig, "fig1_phase2_architecture.png")


def fig2_meteorology_and_drift():
    f = pd.read_pickle(P / "features_monitored.pkl")
    o = f[(f["in_span"] == 1) & (f["is_imputed"] == 0)]
    vars_ = [("temp_mean", "Temperature"), ("humidity_mean", "Rel. humidity"), ("wind_speed_mean", "Wind speed"),
             ("blh_mean", "Boundary layer"), ("ventilation_index", "Ventilation idx"),
             ("precipitation", "Precipitation"), ("shortwave_radiation", "Solar radiation")]
    rows = []
    for reg in ("Highveld", "Coastal"):
        g = o[o["region"] == reg]
        for v, lab in vars_:
            rows.append((reg, lab, g[["pm25_obs_w", v]].corr(method="spearman").iloc[0, 1]))
    c = pd.DataFrame(rows, columns=["region", "var", "rho"])
    c.to_csv(TABLES_DIR / "fig2_spearman_weather.csv", index=False)
    fig, (a, b) = plt.subplots(1, 2, figsize=(IEEE_DOUBLE_COL_IN, 2.45), gridspec_kw={"width_ratios": [1, 1.25]})
    yy = np.arange(len(vars_))
    for k, (reg, col) in enumerate((("Highveld", C1), ("Coastal", C2))):
        v = c[c.region == reg].set_index("var").loc[[l for _, l in vars_], "rho"].values
        a.barh(yy + (0.2 if k == 0 else -0.2), v, height=0.38, color=col, label=reg,
               hatch="" if k == 0 else "////", edgecolor="white", linewidth=0.5)
    a.set_yticks(yy, [l for _, l in vars_])
    a.invert_yaxis()
    a.axvline(0, color=INK2, lw=0.6)
    a.set_xlabel("Spearman correlation with PM2.5 AQI")
    a.set_title("(a) ERA5 drivers by region", pad=16)
    top_legend(a, 2)
    o = o.assign(Year=pd.to_datetime(o["Date"]).dt.year)
    years = sorted(o["Year"].unique())
    data = [o[o.Year == y]["pm25_obs_w"].values for y in years]
    bp = b.boxplot(data, positions=range(len(years)), widths=0.55, showfliers=False, patch_artist=True,
                   medianprops=dict(color=INK, lw=1.0), whiskerprops=dict(color=INK2, lw=0.7),
                   capprops=dict(color=INK2, lw=0.7))
    for i, (patch, y) in enumerate(zip(bp["boxes"], years)):
        patch.set(facecolor=C1 if y <= 2022 else C2, edgecolor=INK2, lw=0.6, alpha=0.85,
                  hatch="" if y <= 2022 else "////")
    means = [d.mean() for d in data]
    b.plot(range(len(years)), means, "D", color=INK, ms=3.5, label="Mean")
    b.set_xticks(range(len(years)), [str(y) for y in years])
    b.set_ylabel("Observed PM2.5 (AQI)")
    b.set_title("(b) Annual distribution, observed days", pad=16)
    from matplotlib.patches import Patch
    b.legend(handles=[Patch(fc=C1, ec=INK2, label="Development (2019-2022)"),
                      Patch(fc=C2, ec=INK2, hatch="////", label="Post-2022 test")] +
             [plt.Line2D([], [], marker="D", ls="", color=INK, ms=3.5, label="Mean")],
             loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, borderaxespad=0.15,
             handlelength=1.5, columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig2_meteorology_and_drift.png")


def fig3_ablation():
    t = pd.read_csv(TABLES_DIR / "table3b_feature_ablation.csv")
    t = t[~t["Features"].str.contains("raw")]
    steps = list(dict.fromkeys(t["Features"]))
    fig, ax = plt.subplots(figsize=(IEEE_DOUBLE_COL_IN, 2.3))
    x = np.arange(len(steps))
    for k, (m, col, mk) in enumerate((("CatBoost", C1, "o"), ("XGBoost", C2, "s"), ("LightGBM", C3, "^"))):
        g = t[t.Model == m].set_index("Features").reindex(steps)
        lo = np.array([ci_parse(s)[0] if isinstance(s, str) else np.nan for s in g["95% CI"]])
        hi = np.array([ci_parse(s)[1] if isinstance(s, str) else np.nan for s in g["95% CI"]])
        r = g["RMSE"].astype(float).values
        ax.errorbar(x + (k - 1) * 0.18, r, yerr=[r - lo, hi - r], fmt=mk, color=col, ms=5, capsize=2,
                    elinewidth=0.9, label=m, markeredgecolor="white", markeredgewidth=0.5)
    inc = {"F1": "F1", "F1+F2": "+F2", "F1+F2+F3lag": "+F3 (lags only)", "F1+F2+F3": "+F3 (with same day)",
           "F1+F2+F3+F4": "+F4", "F1+F2+F3+F4+F5": "+F5"}
    ax.set_xticks(x, [inc.get(s, s) for s in steps])
    ax.set_ylabel("RMSE, observed 2022 days")
    ax.set_xlabel("Feature groups added cumulatively")
    top_legend(ax, 3)
    save(fig, "fig3_ablation_feature_groups.png")


def fig4_loco_unmonitored():
    t = pd.read_csv(TABLES_DIR / "table4_loco_and_unmonitored.csv")
    t = t[t.City != "Average"]
    u = pd.read_csv(TABLES_DIR / "table4b_unmonitored_2022.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(IEEE_DOUBLE_COL_IN, 2.7), gridspec_kw={"width_ratios": [1.6, 1]})
    series = [("Coords CB", "Phase 1 features (coords)", C1, ""),
              ("F3+F4 CB", "Phase 2 GBDT (F3+F4)", C2, "////"),
              ("ST-GNN", "Phase 2 ST-GNN", C3, "....")]
    series = [s for s in series if s[0] in t.columns]
    x = np.arange(len(t))
    w = 0.8 / len(series)
    for k, (col, lab, c, h) in enumerate(series):
        a.bar(x + (k - (len(series) - 1) / 2) * w, t[col].astype(float), width=w * 0.92, color=c, label=lab,
              hatch=h, edgecolor="white", linewidth=0.4)
    a.set_xticks(x, t.City, rotation=40, ha="right")
    a.set_ylabel("LOCO RMSE (AQI)")
    a.set_title("(a) Leave-one-city-out RMSE, observed days")
    useries = [("Phase 1", "Phase 1 coords", C1, "o"), ("F3+F4 CB", "GBDT (F3+F4)", C2, "s"),
               ("ST-GNN", "ST-GNN", C3, "^")]
    yy = np.arange(len(u))
    for k, (col, lab, c, mk) in enumerate([s for s in useries if s[0] in u.columns]):
        b.plot(u[col].astype(float), yy + (k - 1) * 0.18, mk, color=c, ms=5.5, label=lab,
               markeredgecolor="white", markeredgewidth=0.5)
    b.set_yticks(yy, u.City)
    b.invert_yaxis()
    b.set_xlabel("Mean 2022 PM2.5 estimate (AQI)")
    b.set_title("(b) Unmonitored towns, 2022 mean")
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.patches import Patch
    hd = [(Patch(fc=c, hatch=h, ec="white", lw=0.4), plt.Line2D([], [], marker=mk, ls="", color=c, ms=5))
          for (_, _, c, h), mk in zip(series, ("o", "s", "^"))]
    fig.tight_layout(w_pad=1.2, rect=(0, 0, 1, 0.9))
    fig.legend(hd, ["Phase 1 features (coordinates)", "Phase 2 GBDT (F3+F4)", "Phase 2 ST-GNN"][:len(hd)],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)}, loc="upper center",
               bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=2.6, columnspacing=1.6)
    save(fig, "fig4_loco_and_unmonitored.png")


def fig5_longitudinal():
    t = pd.read_csv(TABLES_DIR / "table5_longitudinal_2023_2025_and_2026.csv")
    nd = t[t.Task == "next day"]
    lh = pd.read_pickle(P / "preds_annual_issue.pkl")
    p1 = pd.read_pickle(P / "phase1_2023_vs_actual.pkl")
    fig, (a, b) = plt.subplots(1, 2, figsize=(IEEE_DOUBLE_COL_IN, 2.55), gridspec_kw={"wspace": 0.28})
    strat = [("Static", C1, "o", "-"), ("Walk-forward", C2, "s", "--"), ("Adaptive", C3, "^", "-.")]
    years = sorted(nd.Year.astype(str).unique())
    x = np.arange(len(years))
    for k, (s, c, mk, ls) in enumerate(strat):
        g = nd[nd.Strategy == s].set_index(nd[nd.Strategy == s].Year.astype(str)).reindex(years)
        a.bar(x + (k - 1) * 0.27, g.RMSE.astype(float), width=0.25, color=c, label=s,
              hatch=["", "////", "...."][k], edgecolor="white", linewidth=0.4)
        b.plot(x, g["PICP %"].astype(float), marker=mk, ls=ls, color=c, label=s, ms=5)
    # post-hoc diagnostic: pooled RMSE without the cities flagged by the data-quality screen
    e_path = TABLES_DIR / "table5e_longitudinal_by_city.csv"
    if e_path.exists():
        e = pd.read_csv(e_path)
        e = e[e.City.str.startswith("All except")]
        e["Year"] = e["Year"].astype(str)
        e = e.set_index("Year").reindex(years)
        for k, (s, c, mk, ls) in enumerate(strat):
            a.plot(x + (k - 1) * 0.27, e[s].astype(float), ls="none", marker="D", ms=5, mfc="white",
                   mec=INK, mew=1.0, label="Excl. flagged" if k == 0 else None, zorder=4)
    a.set_xticks(x, years)
    a.set_ylabel("RMSE (observed days)")
    a.set_title("(a) Next-day RMSE by test year")
    hh, ll = a.get_legend_handles_labels()
    if ll and ll[0] == "Excl. flagged":
        hh, ll = hh[1:] + hh[:1], ll[1:] + ll[:1]
    a.legend(hh, ll, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.13), handlelength=1.4,
             columnspacing=0.8, handletextpad=0.4)
    b.axhline(80, color=INK2, lw=0.8, ls=":")
    b.text(0.08, 80.6, "nominal 80%", ha="left", va="bottom", fontsize=8, color=INK2)
    b.set_xticks(x, years)
    b.set_ylabel("PI coverage, PICP (%)")
    b.set_title("(b) 80% interval coverage")
    save(fig, "fig5_longitudinal_2023_2025_eval.png")


def fig6_forecast_2026():
    lh = pd.read_pickle(P / "preds_annual_issue.pkl")
    f = lh[lh.year == 2026]
    hold = P / "za_pm25_2026_holdout.csv"
    h = pd.read_csv(hold) if hold.exists() else None
    pref = ["Johannesburg", "Pretoria", "Vereeniging", "Middelburg", "Durban", "Cape Town", "Port Elizabeth",
            "Bloemfontein", "Klerksdorp", "Worcester", "East London", "Richards Bay"]
    cities = [c for c in ("Johannesburg", "Pretoria", "Cape Town") if c in set(f.City)]
    n = len(cities)
    if n == 0:
        return
    rows = int(np.ceil(n / 3))
    fig, axes = plt.subplots(rows, 3, figsize=(IEEE_DOUBLE_COL_IN, 1.75 * rows + 0.35), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, c in zip(axes, cities):
        g = f[f.City == c].sort_values("Date")
        d = pd.to_datetime(g.Date)
        ax.fill_between(d, g.pi_lo, g.pi_hi, color=C1, alpha=0.2, lw=0, label="80% conformal PI")
        ax.plot(d, g.pred_prior, color=C1, lw=1.0, label="2026 forecast")
        if h is not None:
            o = h[h.City == c]
            if len(o):
                ax.plot(pd.to_datetime(o.Date), o.pm25_obs, ".", color=C2, ms=1.6, label="2026 observed (ex post)")
        ax.set_title(c)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    for ax in axes[n:]:
        ax.set_visible(False)
    for ax in axes[::3]:
        ax.set_ylabel("PM2.5 (AQI)")
    hd, lb = axes[0].get_legend_handles_labels()
    fig.legend(hd, lb, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.02), markerscale=4)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "fig6_forecast_2026_conformal.png")


def fig7_classification():
    cms = json.loads((P / "classification_confusion.json").read_text())
    c = pd.read_csv(P / "classification_results.csv")
    split = c["Split"].unique().tolist()[-1]
    sel = [m for m in cms if m["Split"] == split and m["Horizon"] == "t+1"]
    order = [("Persistence", "-"), ("LightGBM", "Unweighted"), ("LightGBM", "Balanced"), ("LightGBM", "SMOTE")]
    fig = plt.figure(figsize=(IEEE_DOUBLE_COL_IN, 2.25))
    gs = fig.add_gridspec(1, 4, wspace=0.12)
    labels = ["G", "M", "USG", "U", "VU", "H"]
    for k, (m, s) in enumerate(order):
        ax = fig.add_subplot(gs[0, k])
        e = next((x for x in sel if x["Model"] == m and x["Imbalance"] == s), None)
        if e is None:
            ax.set_visible(False)
            continue
        cm = np.array(e["cm"], float)
        keep = [i for i in range(6) if cm[i].sum() > 0 or cm[:, i].sum() > 0]
        cm = cm[np.ix_(keep, keep)]
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap=SEQ, vmin=0, vmax=1)
        for i in range(len(keep)):
            for j in range(len(keep)):
                ax.text(j, i, f"{100 * norm[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(keep)), [labels[i] for i in keep])
        ax.set_yticks(range(len(keep)), [labels[i] for i in keep] if k == 0 else [])
        ax.grid(False)
        ax.set_title(f"{m}\n{s if s != '-' else 'class(t) as class(t+1)'}", fontsize=8)
        ax.set_xlabel("Predicted (row %)")
        if k == 0:
            ax.set_ylabel("True")
    save(fig, "fig7_leakfree_classification_cm.png")


def fig8_shap():
    z = np.load(P / "shap_values_2022.npz", allow_pickle=True)
    sv, X, cols, region = z["shap"], z["X"], list(z["cols"]), z["region"]
    imp = np.abs(sv).mean(0)
    top = np.argsort(imp)[::-1][:12]
    fig, (a, b) = plt.subplots(1, 2, figsize=(IEEE_DOUBLE_COL_IN, 3.1), gridspec_kw={"width_ratios": [1.35, 1]})
    r = np.random.default_rng(42)
    for rank, j in enumerate(top):
        v = X[:, j]
        ok = ~np.isnan(v)
        lo, hi = np.nanpercentile(v, 5), np.nanpercentile(v, 95)
        colv = np.clip((v - lo) / (hi - lo + 1e-9), 0, 1)
        y = rank + r.uniform(-0.3, 0.3, len(v))
        a.scatter(sv[ok, j], y[ok], c=colv[ok], cmap="coolwarm", s=1.5, lw=0, rasterized=True, vmin=0, vmax=1)
        a.scatter(sv[~ok, j], y[~ok], color=GRAY, s=1.5, lw=0, rasterized=True)
    a.set_yticks(range(len(top)), [cols[j] for j in top])
    a.invert_yaxis()
    a.axvline(0, color=INK2, lw=0.6)
    a.set_xlabel("SHAP value (AQI units)")
    a.set_title("(a) TreeSHAP, observed 2022 days", pad=16)
    sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=a, fraction=0.04, pad=0.02, ticks=[0, 1])
    cb.ax.set_yticklabels(["low", "high"])
    cb.set_label("Feature value")
    top10 = top[:10]
    yy = np.arange(len(top10))
    for k, (reg, col, hch) in enumerate((("Highveld", C1, ""), ("Coastal", C2, "////"))):
        sel = region == reg
        if not sel.any():
            continue
        v = np.abs(sv[sel][:, top10]).mean(0)
        b.barh(yy + (k - 0.5) * 0.38, v, height=0.36, color=col, hatch=hch, label=reg, edgecolor="white", linewidth=0.4)
    b.set_yticks(yy, [cols[j] for j in top10])
    b.invert_yaxis()
    b.set_xlabel("Mean |SHAP| (AQI units)")
    b.set_title("(b) Highveld vs coastal drivers", pad=16)
    top_legend(b, 2)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig8_shap_explainability.png")


def fig9_error_regimes():
    e = pd.read_csv(P / "error_regimes_2022.csv")
    e = e[e.Regime != "All"]
    res = pd.read_csv(P / "residuals_2022.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(IEEE_SINGLE_COL_IN * 2, 2.2))
    x = np.arange(len(e))
    a.bar(x - 0.2, e["Share %"], width=0.38, color=C1, label="Share of days")
    a.bar(x + 0.2, e["Share of SSE %"], width=0.38, color=C2, hatch="////", edgecolor="white", label="Share of squared error")
    a.set_xticks(x, e.Regime)
    a.set_xlabel("Observed PM2.5 regime (AQI)")
    a.set_ylabel("%")
    a.set_title("(a) Error-regime decomposition, 2022", pad=16)
    top_legend(a, 2)
    for reg, (col, mk) in REGION_STYLE.items():
        g = res[res.region == reg].groupby("month")["resid"].mean()
        if len(g):
            b.plot(g.index, g.values, marker=mk, color=col, ms=4, label=reg)
    b.axhline(0, color=INK2, lw=0.6)
    b.set_xticks(range(1, 13), list("JFMAMJJASOND"))
    b.set_ylabel("Mean residual (pred - obs)")
    b.set_title("(b) Monthly bias by region", pad=16)
    top_legend(b, 3)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig9_error_regimes_residuals.png")


def fig10_multihorizon():
    t = pd.read_csv(TABLES_DIR / "table6_multihorizon_conformal.csv")
    fig, a = plt.subplots(figsize=(IEEE_SINGLE_COL_IN, 2.1))
    h = t["h (days)"].astype(int)
    a.plot(h, t["RMSE"].astype(float), "o-", color=C1, label="Direct GBDT")
    a.plot(h, t["Pers. RMSE"].astype(float), "s--", color=C2, label="Persistence")
    a.set_xscale("log")
    a.set_xticks(h, [str(v) for v in h])
    a.set_xlabel("Horizon h (days)")
    a.set_ylabel("RMSE, 2022 (AQI)")
    top_legend(a, 2)
    for hv, p in zip(h, t["PICP %"].astype(float)):
        a.annotate(f"{p:.0f}%", (hv, float(t.loc[h == hv, "RMSE"].iloc[0])), textcoords="offset points",
                   xytext=(0, 6), ha="center", fontsize=8, color=INK2)
    a.set_title("Direct multi-horizon error (labels: PICP)", pad=16)
    save(fig, "fig10_multihorizon.png")


def fig11_drift():
    p = P / "drift_metrics.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    d = d[d.City != "All cities"]
    piv = d.pivot(index="City", columns="Year", values="Mean shift")
    fig, a = plt.subplots(figsize=(IEEE_SINGLE_COL_IN, 2.9))
    m = np.nanmax(np.abs(piv.values))
    im = a.imshow(piv.values, cmap="RdBu_r", vmin=-m, vmax=m, aspect="auto")
    a.set_xticks(range(piv.shape[1]), [str(c) for c in piv.columns])
    a.set_yticks(range(piv.shape[0]), piv.index)
    a.grid(False)
    ks = d.pivot(index="City", columns="Year", values="KS").reindex(piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            if not np.isnan(piv.values[i, j]):
                v = piv.values[i, j]
                a.text(j, i, f"{v:+.0f} ({ks.values[i, j]:.2f})", ha="center", va="center",
                       fontsize=8, color="white" if abs(v) > 0.6 * m else INK)
    cb = fig.colorbar(im, ax=a, fraction=0.05, pad=0.02)
    cb.set_label("Mean shift vs 2019-2022 (AQI)")
    a.set_title("Mean shift (KS statistic) vs 2019-2022")
    save(fig, "fig11_drift_by_city.png")


def run():
    for fn in (fig1_architecture, fig2_meteorology_and_drift, fig3_ablation, fig4_loco_unmonitored,
               fig5_longitudinal, fig6_forecast_2026, fig7_classification, fig8_shap,
               fig9_error_regimes, fig10_multihorizon, fig11_drift):
        try:
            fn()
        except FileNotFoundError as e:
            print(f"  {fn.__name__}: skipped (missing {e.filename})")


if __name__ == "__main__":
    run()
