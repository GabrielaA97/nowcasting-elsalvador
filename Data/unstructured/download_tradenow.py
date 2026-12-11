"""
download_tradenow.py
Download IMF PortWatch "TradeNow": monthly nowcasts of a country's merchandise
trade built from vessel (AIS) data (Arslanalp et al., IMF WP/26/99).

Usage (on your own computer):
    python download_tradenow.py --iso3 SLV
Output: tradenow_SLV.csv (all fields as published, one row per month)

Author : Gabriela Aquino
"""

import argparse
import time

import pandas as pd
import requests

ROOT = "https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services"
SERVICE = "Monthly_TradeNow"
PAGE = 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iso3", default="SLV")
    a = ap.parse_args()
    layer = f"{ROOT}/{SERVICE}/FeatureServer/0"
    info = requests.get(layer, params={"f": "json"}, timeout=60).json()
    if "fields" not in info:
        raise SystemExit(f"Service {SERVICE} not reachable: {info}")
    fields = [f["name"] for f in info["fields"]]
    print("Fields:", fields)
    lower = {f.lower(): f for f in fields}
    key = next((lower[k] for k in ("iso3", "iso_3", "country_iso3", "iso") if k in lower), None)
    where = f"{key}='{a.iso3}'" if key else ("country='El Salvador'" if "country" in lower else "1=1")
    rows, offset = [], 0
    while True:
        js = requests.get(layer + "/query", params={"where": where, "outFields": "*", "f": "json",
                          "resultOffset": offset, "resultRecordCount": PAGE}, timeout=60).json()
        if "error" in js:
            raise SystemExit(js["error"])
        feats = js.get("features", [])
        rows += [f["attributes"] for f in feats]
        if len(feats) < PAGE and not js.get("exceededTransferLimit"):
            break
        offset += PAGE
        time.sleep(0.2)
    df = pd.DataFrame(rows)
    for c in df.columns:
        if c.lower() in ("date", "month_date", "period") and pd.api.types.is_numeric_dtype(df[c]):
            df[c] = pd.to_datetime(df[c], unit="ms")
    out = f"tradenow_{a.iso3}.csv"
    df.to_csv(out, index=False)
    print(f"{len(df)} rows written to {out} (filter: {where})")


if __name__ == "__main__":
    main()
