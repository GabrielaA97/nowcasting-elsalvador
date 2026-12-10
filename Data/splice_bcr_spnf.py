"""Splice the two BCR monthly SPNF tables into one parsed CSV.
  old = 'Sector Público No Financiero (Serie 1994-2025)'   -> used up to 2019-12
  new = 'Sector Público No Financiero (Serie desde enero de 2020)' -> used from 2020-01
The new table no longer splits 'Contribuciones a la Seguridad Social' from 'No Tributarios'
(new No Tributarios = old CSS + old No Tributarios, verified 2020-2025, max diff 2.0).
So the spliced 'No Tributarios (incl. contribuciones a la seguridad social)' = old CSS+NOT (<=2019), new NOT (>=2020).
Usage: python splice_bcr_spnf.py OLD_PARSED.csv NEW_PARSED.csv OUT.csv"""
import sys, pandas as pd
old = pd.read_csv(sys.argv[1], index_col=0, parse_dates=True)
new = pd.read_csv(sys.argv[2], index_col=0, parse_dates=True)
pick = lambda df, k: df[[c for c in df.columns if c.startswith(k)][0]]
SPLIT = pd.Timestamp("2020-01-01")
series = {
    "No Tributarios incl. Contribuciones a la Seguridad Social": (pick(old, "Contribuciones a la Seguridad Social") + pick(old, "No Tributarios"), pick(new, "No Tributarios")),
    "Superávit de Operación de Empresas Públicas": (pick(old, "Superávit de Operación"), pick(new, "Superávit de Operaciones")),
    "Gasto de Consumo": (pick(old, "Consumo"), pick(new, "Gasto de Consumo")),
    "Inversión Bruta": (pick(old, "Inversión Bruta"), pick(new, "Inversión Bruta")),
    "Superávit/Déficit Global Excluyendo Donaciones": (pick(old, "Excluyendo Donaciones"), pick(new, "Excluyendo Donaciones")),
}
out = pd.DataFrame({k: pd.concat([o[o.index < SPLIT], n[n.index >= SPLIT]]) for k, (o, n) in series.items()})
out["_status"] = ["serie_1994_2025" if d < SPLIT else "serie_desde_2020" for d in out.index]
out.index.name = "date"
out.to_csv(sys.argv[3])
print(f"{sys.argv[3]}: {out.shape[1]-1} series, {out.index.min():%Y-%m} to {out.index.max():%Y-%m} (split {SPLIT:%Y-%m})")
