"""
download_portwatch.py
Download IMF PortWatch daily port activity and trade estimates for all ports of
a country (default El Salvador: Acajutla, La Union, ...) and aggregate to monthly.

PortWatch (portwatch.imf.org) is public; data come from its ArcGIS FeatureServer
("Daily_Trade_Data"), available from 2019-01-01, updated weekly.

Usage (run on your own computer; needs internet access to services9.arcgis.com):
    pip install requests pandas
    python download_portwatch.py --iso3 SLV --out portwatch_SLV

Outputs
    portwatch_SLV_daily.csv    one row per port and day, all fields as published
    portwatch_SLV_monthly.csv  country totals by month (sum of numeric fields,
                               e.g. portcalls, import, export; plus n_days)

Author : Gabriela Aquino
"""

import argparse
import time

import pandas as pd
import requests

ROOT = "https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services"
PAGE = 1000
URL = None


def find_service():
    """PortWatch has renamed its services over time: list them and pick the daily port one."""
    js = requests.get(ROOT, params={"f": "json"}, timeout=60).json()
    names = [s["name"] for s in js.get("services", [])]
    print("PortWatch services found:", ", ".join(names) or "(none)")
    pref = ["Daily_Ports_Data", "Daily_Port_Data", "Daily_Trade_Data"]
    cands = [n for n in pref if n in names] + [n for n in names if "port" in n.lower()
                                                and "daily" in n.lower() and n not in pref]
    for n in cands:
        url = f"{ROOT}/{n}/FeatureServer/0"
        info = requests.get(url, params={"f": "json"}, timeout=60).json()
        if "fields" in info:
            print(f"Using service {n}; fields: {[f['name'] for f in info['fields']]}")
            return url + "/query", [f["name"] for f in info["fields"]]
    raise SystemExit("No daily port service found. Download the CSV by hand from portwatch.imf.org (Ports).")


def fetch(where):
    rows, offset = [], 0
    while True:
        params = {"where": where, "outFields": "*", "f": "json", "orderByFields": "ObjectId",
                  "resultOffset": offset, "resultRecordCount": PAGE}
        r = requests.get(URL, params=params, timeout=60)
        r.raise_for_status()
        js = r.json()
        if "error" in js:
            raise RuntimeError(js["error"])
        feats = js.get("features", [])
        rows += [f["attributes"] for f in feats]
        print(f"  {len(rows)} rows", end="\r")
        if len(feats) < PAGE and not js.get("exceededTransferLimit"):
            break
        offset += PAGE
        time.sleep(0.2)
    print()
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iso3", default="SLV")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or f"portwatch_{a.iso3}"
    global URL
    URL, fields = find_service()
    lower = {f.lower(): f for f in fields}
    wheres = []
    if "iso3" in lower:
        wheres.append(f"{lower['iso3']}='{a.iso3}'")
    if "country" in lower and a.iso3 == "SLV":
        wheres.append(f"{lower['country']}='El Salvador'")
    df = None
    for where in wheres:
        try:
            df = fetch(where)
            if len(df):
                break
        except Exception as e:  # field name differs between releases
            print(f"  query {where!r} failed: {e}")
    if df is None or df.empty:
        raise SystemExit("No data returned. Check the field names at portwatch.imf.org (Data & Methodology).")
    dcol = next(c for c in df.columns if c.lower() == "date")
    d = pd.to_datetime(df[dcol], unit="ms", errors="coerce")
    if d.isna().all():
        d = pd.to_datetime(df[dcol], errors="coerce")
    df["date"] = d.dt.tz_localize(None) if d.dt.tz is not None else d
    df = df.sort_values(["date"]).drop(columns=[c for c in df.columns if c != "date" and c.lower() == "date"])
    df.to_csv(f"{out}_daily.csv", index=False)
    num = df.select_dtypes("number").drop(columns=[c for c in df.columns if c.lower() in
                                                   ("objectid", "year", "month", "day", "fid")], errors="ignore")
    m = num.groupby(df["date"].dt.to_period("M")).sum()
    m["n_days"] = df.groupby(df["date"].dt.to_period("M"))["date"].nunique()
    m.index = m.index.to_timestamp()
    m.index.name = "date"
    m.to_csv(f"{out}_monthly.csv")
    ports = sorted(df[[c for c in df.columns if c.lower() == "portname"][0]].unique()) if any(
        c.lower() == "portname" for c in df.columns) else []
    print(f"{len(df)} daily rows, ports: {ports}, {m.index.min():%Y-%m} to {m.index.max():%Y-%m}")
    print(f"Written: {out}_daily.csv, {out}_monthly.csv")


if __name__ == "__main__":
    main()
