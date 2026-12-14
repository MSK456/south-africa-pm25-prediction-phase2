"""Run the complete Phase 2 pipeline (SEED = 42).

    .\\.venv\\Scripts\\python.exe run_all.py            # everything
    .\\.venv\\Scripts\\python.exe run_all.py --from 5   # resume at step 5

Steps write CSV/LaTeX tables to results/tables, figures to results/figures
(copied to paper/figures and paper/tables), and finally regenerate and audit
the paper numbers.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))

import warnings  # noqa: E402

warnings.filterwarnings("ignore")

STEPS = [
    ("Fetch / load ERA5 meteorology", "fetch_meteorology", "fetch_all"),
    ("Causal preprocessing 2019-2025", "preprocess_causal", "preprocess"),
    ("RQ1/RQ2 baselines, GBDTs, ablations, LOCO, unmonitored", "train_baselines_and_gbdt", "run"),
    ("RQ1/RQ2 ST-GNN", "train_stgnn", "run"),
    ("Multi-horizon forecasting + CQR", "train_forecasting", "run"),
    ("RQ4 longitudinal 2023-2025 + 2026 forecast", "train_longitudinal_2023_2026", "run"),
    ("RQ3 leakage-free AQI classification", "train_classification", "run"),
    ("TreeSHAP and residual diagnostics", "explainability_shap", "run"),
    ("Statistics and tables", "stats_and_ablations", "run"),
    ("Figures", "make_figures", "run"),
]


def main():
    start = int(sys.argv[sys.argv.index("--from") + 1]) if "--from" in sys.argv else 1
    import importlib

    from config import set_global_seed
    t_all = time.time()
    times = []
    for i, (label, mod, fn) in enumerate(STEPS, 1):
        if i < start:
            continue
        print(f"\n[{i}/{len(STEPS)}] {label}")
        set_global_seed()
        t0 = time.time()
        getattr(importlib.import_module(mod), fn)()
        times.append((label, time.time() - t0))
        print(f"    ({times[-1][1]:.0f} s)")
    if start == 1:
        import pandas as pd
        from config import TABLES_DIR
        rt = pd.DataFrame(times, columns=["Step", "Seconds"])
        rt.loc[len(rt)] = ["Total", time.time() - t_all]
        rt["Minutes"] = (rt["Seconds"] / 60).round(0).astype(int).astype(str)
        rt["Seconds"] = rt["Seconds"].round(0).astype(int).astype(str)
        rt.to_csv(TABLES_DIR / "runtime.csv", index=False)
    import verify_paper_numbers as v
    if (v.SPEC).exists():
        print("\n[paper] regenerating numbers.tex and auditing")
        v.write_numbers()
        rc = v.audit()
    else:
        rc = 0
    print("\nRuntime per step:")
    for label, s in times:
        print(f"  {s:7.0f} s  {label}")
    print(f"  {time.time() - t_all:7.0f} s  total")
    sys.exit(rc)


if __name__ == "__main__":
    main()
