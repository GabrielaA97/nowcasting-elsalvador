"""Parse a BCR 'estadisticas.bcr.gob.sv' monthly CSV (months in columns, e.g. 2012-1(r))
into a tidy monthly table (date index, one column per series row) + a _status column."""
import re, sys, pandas as pd
f, out = sys.argv[1:3]
d = pd.read_csv(f, header=None, encoding="utf-8")
hdr_row = next(i for i in range(len(d)) if str(d.iloc[i, 0]).strip() in ("Concepto", ""))
hdr = d.iloc[hdr_row, 1:].astype(str)
m = hdr.str.extract(r"^\s*(\d{4})-(\d{1,2})\s*(?:\((\w)\))?")
dates = pd.to_datetime(m[0] + "-" + m[1].str.zfill(2) + "-01")
rows = d.iloc[hdr_row + 1:]
rows = rows[rows.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").notna().any(axis=1)]
names = rows[0].astype(str).str.strip().str.replace(r"^\d+(\.\d+)*\s+", "", regex=True)
t = pd.DataFrame(rows.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").values.T,
                 index=pd.DatetimeIndex(dates, name="date"), columns=names)
t = t[t.index.notna()]
assert t.index.is_unique, "duplicate dates"
t["_status"] = m[2].fillna("").values[: len(t)]
t.to_csv(out); print(f"{out}: {t.shape[1]-1} series, {t.index.min():%Y-%m} to {t.index.max():%Y-%m}")
