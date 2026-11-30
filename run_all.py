"""
run_all.py — Run the full El Salvador nowcasting pipeline (November 2026 data)

From this folder:
    python run_all.py            # DFM + final tables (ML and MIDAS already run)
    python run_all.py --all      # everything: ML, benchmarks, MIDAS, DFM, tables
    python run_all.py --no-dfm   # everything except the DFM

Steps
  1. ML models + benchmarks (Models/ml_nowcast_v2.py), original and new config
  2. MIDAS (Models/MIDAS.R)
  3. DFM (run_dfm.R, annual re-estimation)          <- the slow one (hours)
  4. Final comparison: y/y RMSE ranking, MCS, NowHub (Evaluation/05_...)
  5. SHAP for the current nowcast (Evaluation/06_...)

Evaluation 2020Q1-2026Q2; real-time nowcast 2026Q3.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
TEST_END = "2026-06-01"       # last quarter with published GDP
NOWCAST = "2026-09-01"        # quarter to nowcast
ML_OUT = BASE / "Models" / "results" / "ml_v2"
ENV = {**os.environ, "ESA_BASE_DIR": str(BASE), "ESA_TEST_END": NOWCAST}


def step(name, cmd):
    print(f"\n=== {name} ===\n{' '.join(map(str, cmd))}", flush=True)
    t0 = time.time()
    r = subprocess.run(list(map(str, cmd)), cwd=BASE, env=ENV)
    print(f"--- {name}: {'OK' if r.returncode == 0 else 'FAILED'} ({(time.time()-t0)/60:.1f} min)")
    if r.returncode != 0:
        sys.exit(r.returncode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="re-run ML, benchmarks and MIDAS too")
    ap.add_argument("--no-dfm", action="store_true", help="skip the DFM")
    a = ap.parse_args()
    py = sys.executable
    ml = [py, "Models/ml_nowcast_v2.py", "--base", BASE, "--out", ML_OUT,
          "--test-start", "2020-03-01", "--test-end", TEST_END, "--nowcast-date", NOWCAST]

    if a.all:
        step("Benchmarks", ml + ["--models", "bench"])
        for cv, imp in [("holdout", "mean"), ("tscv", "regression")]:
            step(f"ML {cv}+{imp}", ml + ["--models", "ridge,lasso,rf,xgb", "--cv", cv, "--impute", imp])
        step("MIDAS", ["Rscript", "Models/MIDAS.R"])
    if not a.no_dfm:
        step("DFM (annual re-estimation)", ["Rscript", "run_dfm.R"])
    step("Final comparison", [py, "Evaluation/05_final_comparison.py", ML_OUT, BASE,
                              "Data/external_nowhub.csv", "Evaluation/final_nov2026"])
    step("SHAP", [py, "Evaluation/06_shap_current_nowcast.py", BASE, NOWCAST,
                  "holdout", "mean", "Evaluation/final_nov2026/shap"])
    print("\nDone. Tables in Evaluation/final_nov2026/")


if __name__ == "__main__":
    main()
