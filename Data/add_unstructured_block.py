"""
add_unstructured_block.py
Add non-traditional (unstructured) indicators to an existing model dataset, for
the "base vs. base + unstructured" experiment.

Each input is a monthly CSV (column `date` or `month`, one column per indicator).
A spec file says which columns to use and how to transform them:

    series,file,column,transform,months_lag,name
    SAT_NTL,satellite_SLV.csv,NTL_BM,yoy_log,1,Night-time lights (Black Marble)
    PW_CALLS,portwatch_SLV_monthly.csv,portcalls,yoy_log,1,Port calls (PortWatch)

Transforms (all use only past and current data, no look-ahead):
    yoy_log   : log(x_t) - log(x_{t-12})          (lights, NO2, ports: strong seasonality)
    anom      : x_t minus the mean of the same calendar month in previous years
                (expanding; precipitation, vegetation indices)
    mom       : x_t / x_{t-1} - 1                  (as the structured block)
    level     : unchanged

New series go in the global DFM block only (block_g = 1). Values are clipped at
+/-10 like the rest of the data.

Usage
-----
python Data/add_unstructured_block.py <in_data_dir> <spec.csv> <files_dir> <out_data_dir>

Author : Gabriela Aquino
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load(path):
    d = pd.read_csv(path)
    dc = "date" if "date" in d.columns else "month"
    d[dc] = pd.to_datetime(d[dc]).dt.to_period("M").dt.to_timestamp()
    return d.set_index(dc).sort_index()


def transform(s, how):
    s = s.astype(float)
    if how == "yoy_log":
        s = s.where(s > 0)
        return np.log(s) - np.log(s.shift(12))
    if how == "mom":
        return s / s.shift(1) - 1
    if how == "anom":
        out = pd.Series(np.nan, index=s.index)
        for m in range(1, 13):
            x = s[s.index.month == m]
            out.loc[x.index] = x - x.expanding().mean().shift(1)
        return out
    if how == "level":
        return s
    raise ValueError(how)


def main(in_dir, spec_path, files_dir, out_dir):
    in_dir, files_dir, out_dir = Path(in_dir), Path(files_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tf = pd.read_csv(in_dir / "data_tf.csv", parse_dates=["date"]).set_index("date")
    meta = pd.read_csv(in_dir / "meta_data_v2.csv")
    spec = pd.read_csv(spec_path)
    cache, new_meta = {}, []
    for r in spec.itertuples():
        if r.file not in cache:
            cache[r.file] = load(files_dir / r.file)
        x = transform(cache[r.file][r.column], r.transform).clip(-10, 10)
        tf[r.series] = x.reindex(tf.index)
        n = int(tf[r.series].notna().sum())
        first = tf[r.series].first_valid_index()
        print(f"{r.series:10s} {r.transform:8s} lag {r.months_lag}  {n} obs from {first:%Y-%m}")
        new_meta.append({"series": r.series, "name": r.name, "freq": "m", "block_g": 1, "block_s": 0,
                         "block_r": 0, "block_l": 0, "months_lag": int(r.months_lag)})
    meta = pd.concat([meta[~meta.series.isin(spec.series)], pd.DataFrame(new_meta)], ignore_index=True)
    tf.reset_index().to_csv(out_dir / "data_tf.csv", index=False, date_format="%Y-%m-%d")
    meta.to_csv(out_dir / "meta_data_v2.csv", index=False)
    for f in ["series_selection.csv"]:
        if (in_dir / f).exists():
            (out_dir / f).write_bytes((in_dir / f).read_bytes())
    print(f"Written to {out_dir}: {tf.shape[1]} series")


if __name__ == "__main__":
    main(*sys.argv[1:5])
