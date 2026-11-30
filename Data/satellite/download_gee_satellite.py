"""
download_gee_satellite.py
Monthly satellite indicators from Google Earth Engine, for one or several
countries (default: El Salvador, Paraguay, Trinidad and Tobago):

  NTL_VIIRS  : night-time lights, VIIRS DNB monthly composite (stray-light
               corrected), mean radiance (nW/cm2/sr), 2014-01 onward
  NTL_BM     : night-time lights, NASA Black Marble daily (VNP46A2,
               gap-filled, BRDF-corrected), monthly mean of daily images,
               2012-01 onward. Latency of a few days -> the timely one
  NO2        : tropospheric NO2 column, Sentinel-5P (OFFL, plus NRTI for the
               most recent weeks), monthly mean (mol/m2), 2018-07 onward
  PCP        : precipitation, CHIRPS daily, monthly total (mm, area mean),
               1981 onward

For each indicator the script also writes the number of valid daily images
(or valid-pixel share) so incomplete months can be flagged.

Requirements
------------
pip install earthengine-api pandas
A Google Earth Engine account linked to a Cloud project (free for
non-commercial research). Check with ITD before using an IMF account.

Usage
-----
python download_gee_satellite.py --project YOUR_GEE_PROJECT --start 2012-01
    -> satellite_SLV.csv, satellite_PRY.csv, satellite_TTO.csv
python download_gee_satellite.py --project YOUR_GEE_PROJECT --countries SLV   # one country

Author : Gabriela Aquino
"""

import argparse
from datetime import date

import ee
import pandas as pd


def month_starts(start, end):
    return pd.date_range(start, end, freq="MS")


def country_geom(name):
    fc = ee.FeatureCollection("FAO/GAUL/2015/level0").filter(ee.Filter.eq("ADM0_NAME", name))
    return fc.geometry()


def monthly_series(collection_id, band, geom, scale, months, reducer="mean",
                   agg="mean", extra_filter=None, fallback_id=None):
    """Area-average of a monthly aggregate (mean or sum over days) of `band`."""
    rows = []
    for m in months:
        start = ee.Date(m.strftime("%Y-%m-%d"))
        end = start.advance(1, "month")
        col = ee.ImageCollection(collection_id).filterDate(start, end).filterBounds(geom).select(band)
        if extra_filter is not None:
            col = extra_filter(col)
        n = col.size().getInfo()
        if n == 0 and fallback_id:
            col = ee.ImageCollection(fallback_id).filterDate(start, end).filterBounds(geom).select(band)
            n = col.size().getInfo()
        if n == 0:
            rows.append({"date": m, "value": None, "n_images": 0})
            continue
        img = col.sum() if agg == "sum" else col.mean()
        val = img.reduceRegion(
            reducer=ee.Reducer.mean() if reducer == "mean" else ee.Reducer.sum(),
            geometry=geom, scale=scale, maxPixels=1e10, tileScale=4, bestEffort=True,
        ).get(band).getInfo()
        rows.append({"date": m, "value": val, "n_images": n})
        print(f"  {collection_id.split('/')[-1]:12s} {m:%Y-%m}  n={n:3d}  value={val}", flush=True)
    return pd.DataFrame(rows).set_index("date")


COUNTRIES = {"SLV": "El Salvador", "PRY": "Paraguay", "TTO": "Trinidad and Tobago"}


def download_country(iso, name, months, todo):
    geom = country_geom(name)
    out = pd.DataFrame(index=months)
    if "NTL_VIIRS" in todo:
        s = monthly_series("NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG", "avg_rad", geom, 500,
                           months[months >= "2014-01-01"])
        out["NTL_VIIRS"], out["NTL_VIIRS_n"] = s["value"], s["n_images"]
    if "NTL_BM" in todo:
        s = monthly_series("NASA/VIIRS/002/VNP46A2", "Gap_Filled_DNB_BRDF_Corrected_NTL", geom, 500,
                           months[months >= "2012-01-01"])
        out["NTL_BM"], out["NTL_BM_ndays"] = s["value"], s["n_images"]
    if "NO2" in todo:
        s = monthly_series("COPERNICUS/S5P/OFFL/L3_NO2", "tropospheric_NO2_column_number_density",
                           geom, 1113, months[months >= "2018-07-01"],
                           fallback_id="COPERNICUS/S5P/NRTI/L3_NO2")
        out["NO2"], out["NO2_n"] = s["value"], s["n_images"]
    if "PCP" in todo:
        s = monthly_series("UCSB-CHG/CHIRPS/DAILY", "precipitation", geom, 5566, months, agg="sum")
        out["PCP"], out["PCP_ndays"] = s["value"], s["n_images"]
    out.index.name = "date"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True, help="Google Cloud project registered for Earth Engine")
    ap.add_argument("--countries", default="SLV,PRY,TTO", help="ISO3 codes: SLV, PRY, TTO")
    ap.add_argument("--start", default="2012-01")
    ap.add_argument("--end", default=date.today().strftime("%Y-%m"))
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--only", default="NTL_VIIRS,NTL_BM,NO2,PCP")
    a = ap.parse_args()

    try:
        ee.Initialize(project=a.project)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=a.project)

    months = month_starts(a.start, a.end)
    todo = a.only.split(",")
    for iso in a.countries.split(","):
        name = COUNTRIES[iso.strip().upper()]
        print(f"\n=== {name} ===", flush=True)
        try:
            out = download_country(iso, name, months, todo)
        except Exception as e:  # keep going with the other countries
            print(f"  FAILED for {name}: {e}")
            continue
        path = f"{a.outdir}/satellite_{iso.upper()}.csv"
        out.to_csv(path, date_format="%Y-%m-%d")
        print(f"Saved {path}: {out.shape[0]} months")
    print("Check the *_n / *_ndays columns: the last month is usually incomplete.")


if __name__ == "__main__":
    main()
