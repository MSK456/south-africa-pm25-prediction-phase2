# Phase 2: Meteorology-Informed Spatiotemporal Modeling, Longitudinal Walk-Forward Adaptation, and Leakage-Free AQI Forecasting for Urban PM2.5 in South Africa

FAST-NUCES Islamabad, Machine Learning (Section AI-5B), Instructor: Sir Ahmad Raza.
Group 46: Shaheed Khan (24I-0037), Abuzar Ali (24I-0041).

Base paper: T. D. Morapedi and I. C. Obagbuwa, "Air pollution particulate matter (PM2.5)
prediction in South African cities using machine learning techniques", *Frontiers in
Artificial Intelligence* 6:1230087, 2023, DOI `10.3389/frai.2023.1230087`.

This folder is self-contained: code, data access instructions, results, figures and the
IEEE conference paper (`paper/`). It reads the frozen Phase 1 folder (`../phase1/`) only
to (i) score Phase 1's published 2023 forecast against real 2023 data and (ii) print Phase 1
reference numbers next to ours. Nothing in `../phase1/` is modified. The submission zip
contains only the Phase 1 output files that this code reads.

## 1. Research questions

Table and figure numbers here are file names; Section 6 maps them to the paper.

| RQ | Question | Main outputs |
|---|---|---|
| RQ1 | How much do causal preprocessing, short-term lags and ERA5 meteorology improve next-day PM2.5 prediction on observed days? | Table 2, Table 3, Table 3b, Fig. 3 |
| RQ2 | Do weather, terrain and leak-free IDW neighbour signals (GBDT and ST-GNN) reduce leave-one-city-out error and break Phase 1's identical predictions for unmonitored towns? | Table 4, 4b, 4c, Fig. 4 |
| RQ3 | With same-day leakage removed (t+1, t+3 targets), how do imbalance strategies change macro-F1 and event recall? | Table 7, 7b, 7c, Fig. 7 |
| RQ4 | How much does a static 2022 model degrade over 2023-2025 versus walk-forward and recency-weighted adaptive retraining with online conformal intervals, and what is the calibrated 2026 forecast? | Table 5, 5b, 5c, 5d, Fig. 5, 6, 11 |

## 2. Folder layout

```text
phase2/
  data/raw/         WAQI annual CSVs (not redistributed, see Section 3)
  data/external/    cached ERA5 weather, elevation, coast distance, DOY climatology
  data/processed/   created by run_all.py (extracts, panel, features, predictions; not shipped)
  src/              pipeline modules (listed in Section 5)
  results/tables/   every table as CSV + LaTeX
  results/figures/  every figure (300 dpi PNG)
  paper/            IEEE conference paper (main.tex, sections/, tables/, figures/, numbers.tex)
  requirements.txt  exact package versions (pip freeze of .venv)
  run_all.py        runs the whole pipeline and audits the paper numbers
```

## 3. Data

### 3.1 WAQI air quality (primary data, must be downloaded by you)

* Portal: <https://aqicn.org/data-platform/covid19/> (terms: <https://aqicn.org/data-platform/tos/>).
  The portal asks for an e-mail address before each download.
* Download the **full-year** files and save them in `phase2/data/raw/` with these names:
  `waqi-covid19-airqualitydata-2019.csv` ... `waqi-covid19-airqualitydata-2025.csv`
  (required) and `waqi-covid19-airqualitydata-2026.csv` (optional: enables the ex-post
  check of the 2026 forecast on the days observed so far).
* The loader also looks in `../phase1/data/raw/`. Global files are about 110-120 MB each;
  only South African rows (`Country == "ZA"`) are kept (`data/processed/za_raw_<year>.csv`).
* Values are US EPA AQI sub-indices (not micrograms per cubic metre), computed by WAQI as
  the daily median across stations of each city, UTC days.
* If the 2019-2022 files are missing, preprocessing falls back to Phase 1's
  `pm25_clean.csv` for **development only**; the verifier then refuses to pass the paper.

### 3.2 ERA5 meteorology and terrain (downloaded automatically, no key)

* Open-Meteo Historical Weather API (`https://archive-api.open-meteo.com/v1/archive`,
  `models=era5`, GMT days), 2019-01-01 to the latest available day, for the 12 monitored and
  6 unmonitored cities. Daily variables: temperature (mean/max/min), relative humidity,
  dew point, surface pressure, wind speed (mean/max), dominant wind direction,
  precipitation, shortwave radiation; hourly boundary layer height aggregated to daily
  mean and minimum. Engineered: diurnal temperature range, dew-point depression, wind
  u/v, ventilation index (boundary layer height x wind speed).
* Elevation: Open-Meteo elevation API (Copernicus 90 m DEM). Distance to coast: computed
  from a 26-vertex coastline polyline in `src/config.py` (accuracy of order 10 km).
* Known gap: Open-Meteo returns no ERA5 boundary layer height for 2024-01-01 to
  2024-06-30 at any location; these values stay missing (gradient boosting handles
  missing values natively; the ST-GNN sees the standardized mean).
* Cache: `data/external/era5_daily_weather.csv`, `city_metadata.csv`,
  `era5_doy_climatology_2019_2025.csv` (included, so no download is needed).

## 4. Setup (Windows PowerShell)

```powershell
cd phase2
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`torch` is the CPU build; `requirements.txt` points pip at the PyTorch CPU index. Python 3.12.7 was used.

## 5. Running

```powershell
.\.venv\Scripts\python.exe run_all.py
```

Resume from a step with `run_all.py --from <k>`. All randomness is seeded with `SEED = 42`
(`random`, `numpy`, `torch`, scikit-learn, CatBoost, XGBoost, LightGBM; LightGBM runs in
deterministic mode).

| Step | Module | What it does |
|---|---|---|
| 1 | `fetch_meteorology.py` | ERA5 + elevation + coast distance, cached |
| 2 | `preprocess_causal.py` | ZA extraction, `is_imputed`, causal gap filling, outlier flags, co-pollutants |
| 3 | `train_baselines_and_gbdt.py` | leakage audit, 2022 benchmark, F1-F5 ablation, LOCO, unmonitored towns |
| 4 | `train_stgnn.py` | ST-GNN (GRU + graph convolution / GAT), temporal, LOCO, unmonitored |
| 5 | `train_forecasting.py` | direct multi-horizon models h = 1, 3, 7, 14, 30 with CQR |
| 6 | `train_longitudinal_2023_2026.py` | static / walk-forward / adaptive 2023-2025, drift, Phase 1 2023 scoring, 2026 forecast |
| 7 | `train_classification.py` | leakage-free t+1 / t+3 AQI classification, imbalance strategies |
| 8 | `explainability_shap.py` | TreeSHAP, Highveld vs coastal drivers, error regimes |
| 9 | `stats_and_ablations.py` | block-bootstrap CIs, Wilcoxon tests, all tables |
| 10 | `make_figures.py` | all figures |
| - | `verify_paper_numbers.py` | regenerates `paper/numbers.tex` and audits the paper |

Shared helpers: `config.py` (constants, seeds, coordinates, table writer), `modeling.py`
(model factory with inner-validation early stopping), `features_multimodal.py`.

Measured runtime of the final full run (Intel Core i5-1245U, 16 GB RAM, CPU only;
`results/tables/runtime.csv`, log in `results/run_all_final.log`):

| Step | Seconds |
|---|---|
| 1 Fetch / load ERA5 meteorology (cached) | 1 |
| 2 Causal preprocessing 2019-2025 | 6 |
| 3 Baselines, GBDTs, ablations, LOCO, unmonitored | 653 |
| 4 ST-GNN | 368 |
| 5 Multi-horizon forecasting + CQR | 74 |
| 6 Longitudinal 2023-2025 + 2026 forecast | 188 |
| 7 Leakage-free AQI classification | 799 |
| 8 TreeSHAP and residual diagnostics | 7 |
| 9 Statistics and tables | 3 |
| 10 Figures | 4 |
| Total | 2104 (about 35 min) |

A first download of the ERA5 weather adds a few minutes. Two consecutive full runs produced
byte-identical tables except for floating-point noise below the reported precision in
`classification_results_full.csv`.

## 6. Table and figure map

| Paper item | File |
|---|---|
| Table I (data) | `results/tables/table1_dataset_2019_2025_summary.*`, `dataset_totals.csv` |
| Data-quality screen (text, Sec. V) | `table1c_data_quality.*`, `data_quality_all_city_seasons.csv` |
| Table II (leakage audit) | `table2_phase1_vs_causal_audit.*` |
| Table III (benchmark) / ablation | `table3_temporal_and_ablation.*`, `table3b_feature_ablation.*` |
| Table IV (LOCO) / unmonitored towns | `table4_loco_and_unmonitored.*`, `table4b_unmonitored_2022.*`, `table4c_loco_significance.*` |
| Table V (classification) | `table7_leakfree_aqi_classification.*`, `table7b_risk_tiers_and_alert.*`, `table7c_aqi6_second_split.*` |
| Table VI (longitudinal, 2026) | `table5_longitudinal_2023_2025_and_2026.*`, `table5b_drift_all_cities.*`, `table5c_forecast_2026_by_city.*`, `table5d_longitudinal_significance.*`, `table5e_longitudinal_by_city.*` (per-city diagnostic) |
| Table VII (multi-horizon) | `table6_multihorizon_conformal.*` |
| Extra | `table1b_era5_by_region.*`, `table8_error_regimes_2022.*`, `table9_shap_group_share.*`, `drift_metrics_by_city.csv`, `adaptive_lambda_selection.csv`, `co_pollutant_coverage.csv`, `za_species_inventory.csv` |
| Fig. 1 (pipeline) | `results/figures/fig1_phase2_architecture.png` |
| Fig. 2 (ablation) | `fig3_ablation_feature_groups.png` |
| Fig. 3 (weather drivers, drift) | `fig2_meteorology_and_drift.png` |
| Fig. 4 (LOCO, unmonitored towns) | `fig4_loco_and_unmonitored.png` |
| Fig. 5 (confusion matrices) | `fig7_leakfree_classification_cm.png` |
| Fig. 6 (longitudinal) | `fig5_longitudinal_2023_2025_eval.png` |
| Fig. 7 (2026 forecast) | `fig6_forecast_2026_conformal.png` |
| Fig. 8 (SHAP) | `fig8_shap_explainability.png` |
| Not in the paper | `fig9_error_regimes_residuals.png`, `fig10_multihorizon.png`, `fig11_drift_by_city.png` |

## 7. Paper

`paper/main.tex` uses `\documentclass[conference]{IEEEtran}`. Every number in the prose
is a macro from `paper/numbers.tex`, which `verify_paper_numbers.py --write` generates
from `results/tables/*.csv` through `paper/numbers_spec.json`; tables are `\input` from
`paper/tables/` (identical copies of `results/tables/*.tex`).

The paper was compiled on Overleaf with pdfLaTeX (11 pages): upload the `paper/` folder and
set `main.tex` as the main document. Local compile:

```powershell
cd paper
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

## 8. Integrity rules followed

* No early stopping on test data: the last 180 days of each training window form the
  inner validation set; the model is refit on the full window with the chosen rounds.
* No hyperparameter or architecture choice uses 2023-2025 data. The locked model is chosen
  automatically on the 2022 hold-out; the adaptive decay is chosen on the year before each
  test year.
* All metrics are reported on observed days (`is_imputed == 0`); "all rows" metrics are
  reported only for comparison with Phase 1.
* Hyperparameters are fixed a priori in `src/config.py`.
* Post hoc diagnostics are labelled as such. After the 2023-2025 results were computed,
  the 2024 RMSE turned out to be driven by Pretoria (per-city RMSE above 100), whose record
  shows a stuck value of 834 for five days and an October-February level about 3.5 times
  its 2019-2022 level. A rule-based screen applied to every city and season
  (`stats_and_ablations.data_quality`) was added to document this. It removes no data and
  changes no model or headline number; results "excluding flagged cities" appear only as a
  diagnostic (`table5e`, diamonds in Fig. 5).
* Development-time design changes (made on 2019-2022 only, before any 2023-2025 data were
  used): the LOCO feature variant without raw coordinates (`F3+F4 no coordinates`), and the
  ST-GNN output softplus, removal of raw coordinates from its static inputs, exclusion of
  held-out nodes from its PM2.5 scaling statistics, and clipping of its weather/static
  inputs to the monitored-station range (all after the ST-GNN produced negative values for
  unmonitored towns).
