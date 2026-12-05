"""Parse a BCR 'estadisticas.bcr.gob.sv' monthly CSV (months in columns, e.g. 2012-1(r))
into a tidy monthly table (date index, one column per series row) + a _status column."""
import re, sys, pandas as pd
f, out = sys.argv[1:3]
d = pd.read_csv(f, header=None, encoding="utf-8")
hdr_row = next(i for i in range(len(d)) if str(d.iloc[i, 0]).strip() == "Concepto")
hdr = d.iloc[hdr_row, 1:].astype(str)
m = hdr.str.extract(r"^\s*(\d{4})-(\d{1,2})\s*(?:\((\w)\))?")
if m[0].notna().mean() > 0.5:          # format A: '2012-1(r)' in one header row
    dates = pd.to_datetime(m[0] + "-" + m[1].str.zfill(2) + "-01")
    first_data = hdr_row + 1
else:                                   # format B: years in one row, 'Ene (r)' in the next
    MES = {k: i + 1 for i, k in enumerate("Ene Feb Mar Abr May Jun Jul Ago Sep Oct Nov Dic".split())}
    yrs = pd.to_numeric(d.iloc[hdr_row, 1:], errors="coerce").ffill()
    mon = d.iloc[hdr_row + 1, 1:].astype(str).str.extract(r"(Ene|Feb|Mar|Abr|May|Jun|Jul|Ago|Sep|Oct|Nov|Dic)\s*(?:\((\w)\))?")
    dates = pd.to_datetime([f"{int(y)}-{MES[mo]:02d}-01" if isinstance(mo, str) else None for y, mo in zip(yrs, mon[0])])
    m = pd.DataFrame({2: mon[1].values})
    first_data = hdr_row + 2
rows = d.iloc[first_data:]
num = rows.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").notna().any(axis=1)
clean = rows[0].astype(str).str.strip().str.replace(r"^\d+(\.\d+)*\s+(?!d[ií]as\b)", "", regex=True).str.replace(r"\s+", " ", regex=True)
SECTION_WORDS = {"Exportaciones", "Importaciones"}
sections, cur = [], ""
for txt, isnum in zip(clean, num):
    txt = "" if pd.isna(txt) else str(txt)
    if (not isnum and txt and txt.lower() != "nan") or txt in SECTION_WORDS:
        cur = txt
    sections.append(cur)
rows, clean, sections = rows[num.values], clean[num.values], [s_ for s_, k in zip(sections, num) if k]
names = clean
if names.duplicated().any():           # e.g. same activity under Exportaciones and Importaciones
    names = pd.Series([f"{sec} | {n}" if sec and sec != n else n for sec, n in zip(sections, clean)], index=clean.index)
t = pd.DataFrame(rows.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").values.T,
                 index=pd.DatetimeIndex(dates, name="date"), columns=names)
t = t[t.index.notna()]
assert t.index.is_unique, "duplicate dates"
t["_status"] = m[2].fillna("").values[: len(t)]
t.to_csv(out); print(f"{out}: {t.shape[1]-1} series, {t.index.min():%Y-%m} to {t.index.max():%Y-%m}")
