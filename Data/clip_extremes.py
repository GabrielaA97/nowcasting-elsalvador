"""
clip_extremes.py
Cap transformed values at +/- CAP (default 10 = +/-1000% monthly growth).
Such values come from near-zero bases (e.g. EXP_AC +305,000% in 2011) and
dominate the standardization used by the DFM and the ML models. COVID-period
swings of the main indicators are far below the cap and are kept. GDP is
never clipped.

Usage: python Data/clip_extremes.py Data/data_tf.csv [CAP]
"""
import sys
import pandas as pd

path = sys.argv[1]
cap = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
d = pd.read_csv(path, parse_dates=["date"])
cols = [c for c in d.columns if c not in ("date", "GDP")]
n = int((d[cols].abs() > cap).sum().sum())
d[cols] = d[cols].clip(lower=-cap, upper=cap)
d.to_csv(path, index=False, date_format="%Y-%m-%d")
print(f"Clipped {n} values at +/-{cap}")
