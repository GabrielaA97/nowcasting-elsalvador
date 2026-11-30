"""
download_public_series.py
Public non-satellite indicators used by IMF NowHub, for El Salvador, Paraguay
and Trinidad and Tobago. No API key needed (FRED graph CSV endpoint).

Common to all countries (monthly):
  WTI         : crude oil, WTI spot (DCOILWTICO, daily -> monthly mean)
  PCOFFEE_ROB : coffee, robusta (PCOFFROBUSDM)
  PCOFFEE_ARA : coffee, other mild arabica (PCOFFOTMUSDM)
  US_CONS_EMP : US construction employment (USCONS)
  US_HISP_EMP : US Hispanic/Latino employment level (LNS12000009)
  PSOY        : soybeans price (PSOYBUSDM)      - relevant for Paraguay
  PNGAS_US    : natural gas, Henry Hub (MHHNGSP) - relevant for T&T
  PBRENT      : Brent crude (POILBREUSDM)        - relevant for T&T

Country-specific (US Census bilateral trade, NSA, Mil.US$):
  US_EXP_TO   : US exports of goods to the country   (EXP<code>)
  US_IMP_FROM : US imports of goods from the country (IMP<code>)
  Census codes: El Salvador 2110, Trinidad and Tobago 2740, Paraguay 3530

Not downloaded here (get manually): REER (data.imf.org, IMF.STA:EER),
WUI (worlduncertaintyindex.com Excel), China PMI (Haver).

Usage
-----
python download_public_series.py [--outdir .] [--start 2005-01-01]
-> public_common.csv, public_SLV.csv, public_PRY.csv, public_TTO.csv

Author : Gabriela Aquino
"""

import argparse
import io
import urllib.request

import pandas as pd

FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={start}"
COMMON = {
    "WTI": "DCOILWTICO", "PCOFFEE_ROB": "PCOFFROBUSDM", "PCOFFEE_ARA": "PCOFFOTMUSDM",
    "US_CONS_EMP": "USCONS", "US_HISP_EMP": "LNS12000009", "PSOY": "PSOYBUSDM",
    "PNGAS_US": "MHHNGSP", "PBRENT": "POILBREUSDM",
}
CENSUS = {"SLV": "2110", "TTO": "2740", "PRY": "3530"}


def fred(sid, start):
    with urllib.request.urlopen(FRED.format(sid=sid, start=start), timeout=60) as r:
        df = pd.read_csv(io.BytesIO(r.read()))
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")  # "." = missing
    s = df.set_index("date")["value"]
    return s.resample("MS").mean()  # daily/weekly -> monthly mean; monthly unchanged


def grab(mapping, start):
    out = {}
    for name, sid in mapping.items():
        try:
            out[name] = fred(sid, start)
            print(f"  {name:12s} {sid:14s} last {out[name].last_valid_index():%Y-%m}")
        except Exception as e:
            print(f"  {name:12s} {sid:14s} FAILED: {e}")
    df = pd.DataFrame(out)
    df.index.name = "date"
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--start", default="2005-01-01")
    a = ap.parse_args()

    print("Common series")
    grab(COMMON, a.start).to_csv(f"{a.outdir}/public_common.csv", date_format="%Y-%m-%d")
    for iso, code in CENSUS.items():
        print(f"{iso} (Census {code})")
        grab({"US_EXP_TO": f"EXP{code}", "US_IMP_FROM": f"IMP{code}"}, a.start) \
            .to_csv(f"{a.outdir}/public_{iso}.csv", date_format="%Y-%m-%d")
    print("Done.")


if __name__ == "__main__":
    main()
