"""Build the raw model panel (input of prepare_data_v2.R) from the single-source
database workbook ESA_nowcast_base.xlsx (sheets DATA, DEFLATORS, METADATA).

Real series are taken as published; nominal series are divided by their deflator
(CPI or PPI level, column `deflator` in METADATA). Using the index level instead of
the old ratio columns only rescales a series by a constant, so growth rates are
identical. Nominal series stop where their deflator stops.

Usage: python Data/build_panel_from_base.py ESA_nowcast_base.xlsx META.csv OUT_panel.csv
"""
import sys
import pandas as pd

xlsx, meta_path, out = sys.argv[1:4]
data = pd.read_excel(xlsx, sheet_name="DATA", index_col=0, parse_dates=True)
defl = pd.read_excel(xlsx, sheet_name="DEFLATORS", index_col=0, parse_dates=True)
md = pd.read_excel(xlsx, sheet_name="METADATA").set_index("series")
meta = pd.read_csv(meta_path)

idx = data.index.union(defl.index)
data, defl = data.reindex(idx), defl.reindex(idx)
panel = pd.DataFrame(index=idx)
for c in meta.series:
    d = md.loc[c, "deflator"]
    panel[c] = data[c] if d == "none" else data[c] / defl[d]
panel = panel.loc[: panel.dropna(how="all").index.max()]
panel.index.name = "date"
panel.reset_index().to_csv(out, index=False, date_format="%Y-%m-%d")
n_nom = int((md.loc[meta.series, "deflator"] != "none").sum())
print(f"{out}: {panel.shape[1]} series ({n_nom} deflated), {panel.index.min():%Y-%m} to {panel.index.max():%Y-%m}")
