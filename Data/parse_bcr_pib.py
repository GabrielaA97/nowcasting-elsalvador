"""Parse BCR 'PIB T. ... desestacionalizada' CSV (quarters in columns) to a tidy quarterly table."""
import sys, pandas as pd
f, out = sys.argv[1:3]
d = pd.read_csv(f, header=None, encoding='utf-8')
years = d.iloc[3, 1:].ffill()
qs = d.iloc[4, 1:].astype(str).str.extract(r'^\s*(IV|III|II|I)\b')[0]
qm = {'I': 3, 'II': 6, 'III': 9, 'IV': 12}
dates = [pd.Timestamp(int(float(y)), qm[q], 1) for y, q in zip(years, qs)]
rows = d.iloc[5:36]; rows = rows[rows.iloc[:, 1:].notna().any(axis=1)]
names = rows[0].str.strip().str.replace(r'^\d+(\.\d+)?\s+', '', regex=True)
t = pd.DataFrame(rows.iloc[:, 1:].astype(float).values.T, index=pd.DatetimeIndex(dates, name='date'), columns=names)
assert t.index.is_unique
flags = d.iloc[4, 1:].astype(str).str.extract(r'\((\w)\)')[0].fillna('')
t['_status'] = flags.values  # r=revisado, p=preliminar, e=estimado
t.to_csv(out); print(t.shape, t.index.min().date(), t.index.max().date())
