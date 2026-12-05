"""Parse sheet 'IV.1.Préstamos por destino MN' of the BCR harmonized monetary statistics
workbook (Estadísticas Monetarias y Financieras <mes> <año>.xlsx) into a tidy monthly CSV.
Rows run monthly and contiguously from Dec-2001; dates are reconstructed from the month labels."""
import sys, pandas as pd
src, out = sys.argv[1], sys.argv[2]
d = pd.read_excel(src, sheet_name="IV.1.Préstamos por destino MN", header=None)
MES = ["Ene","Feb","Mar","Abr","May","Jun","Jul","Ago","Sep","Oct","Nov","Dic"]
names = ["Consumo - Tarjetas de crédito","Consumo - Otros","Vivienda",
         "Agricultura, ganadería silvicultura, caza y pesca","Industria - Construcción","Industria - Otra",
         "Comercio, restaurantes y hoteles","Servicios - Transporte, almacenamiento y comunicaciones",
         "Servicios - Otros servicios","Otros préstamos no clasificados","Total"]
lab_ = d[1].astype(str).str.strip().str.rstrip(".").str.capitalize()
rows = d[lab_.isin(MES)]
y, m, dates = 2001, 12, []
assert str(rows.iloc[0, 1]).strip() == "Dic"
for lab in lab_[rows.index]:
    if dates:
        m += 1
        if m == 13: y, m = y + 1, 1
    assert MES[m - 1] == lab, (y, m, lab)
    dates.append(pd.Timestamp(y, m, 1))
t = rows.iloc[:, 2:13].apply(pd.to_numeric, errors="coerce")
t.columns, t.index = names, pd.DatetimeIndex(dates, name="date")
t["_status"] = ""
t.to_csv(out)
print(f"{out}: {t.shape[1]-1} series, {t.index.min():%Y-%m} to {t.index.max():%Y-%m}")
