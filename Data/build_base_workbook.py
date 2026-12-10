"""
build_base_workbook.py
Build the single-source data workbook for the El Salvador nowcast:

  DATA       raw series as published (monthly series every month; quarterly
             series only in Mar/Jun/Sep/Dec). Yellow = missing value inside
             the series' own sample (to be filled).
  DEFLATORS  IPC and IPP index levels (raw).
  METADATA   one row per series: code, name, source, unit, frequency, deflator,
             publication lag, DFM blocks, include flag and reason, first/last
             observation, last source update.
  README     how to update + change log.

Inputs
------
--baseline   current workbook (MAIN-RAW + IPC tabs, or a previous base
             workbook with DATA + DEFLATORS)
--meta       meta_data_v2.csv (123 series)       --selection series_selection.csv
--deflmap    deflator_map.csv (series -> IPC/IPP/none)
--update     zero or more  CODEMAP.csv:PARSED.csv  pairs; PARSED is a tidy table
             (date index, one column per source label) and CODEMAP maps
             code -> source label prefix. Updated values overwrite the baseline.

Transformations (deflation, growth rates, selection) are NOT done here; they
live in build_panel_from_raw.py / prepare_data_v2.R.
"""
import argparse
import datetime as dt

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

YEL = PatternFill("solid", fgColor="FFFF00")
HDR = PatternFill("solid", fgColor="D9E1F2")
F = Font(name="Arial", size=10)
FB = Font(name="Arial", size=10, bold=True)


def read_baseline(path):
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    if "DATA" in wb.sheetnames:
        data = pd.read_excel(path, sheet_name="DATA", index_col=0, parse_dates=True)
        defl = pd.read_excel(path, sheet_name="DEFLATORS", index_col=0, parse_dates=True)
        info = pd.read_excel(path, sheet_name="METADATA").set_index("series")
        return data, defl, info[["source", "unit", "name_source"]]
    raw = pd.read_excel(path, "MAIN-RAW (Fill new quarter)", header=None)
    body = raw.iloc[5:].copy()
    idx = pd.to_datetime(body[0], errors="coerce")
    body = body[idx.notna()]
    body.index = pd.DatetimeIndex(idx[idx.notna()]).to_period("M").to_timestamp()
    body.columns = raw.iloc[4].values
    data = body.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
    info = pd.DataFrame({"source": raw.iloc[1, 1:].values, "unit": raw.iloc[2, 1:].values,
                         "name_source": raw.iloc[3, 1:].values}, index=raw.iloc[4, 1:].values)
    ipc = pd.read_excel(path, "IPC (Fill new quarter)", header=None)
    ipc = ipc[pd.to_datetime(ipc[0], errors="coerce").notna()]
    ipc.index = pd.to_datetime(ipc[0]).dt.to_period("M").dt.to_timestamp()
    defl = ipc[[1, 3]].apply(pd.to_numeric, errors="coerce").rename(columns={1: "IPC", 3: "IPP"})
    defl = defl.replace(0, np.nan)
    return data, defl, info


def apply_update(data, codemap_csv, parsed_csv, log):
    cmap = pd.read_csv(codemap_csv)
    src = pd.read_csv(parsed_csv, index_col=0, parse_dates=True)
    for _, r in cmap.iterrows():
        cols = [c for c in src.columns if str(c).strip() == r["source_label"]] or \
               [c for c in src.columns if str(c).strip().startswith(r["source_label"])]
        if len(cols) != 1:
            raise ValueError(f"{r['code']}: label '{r['source_label']}' matched {cols}")
        new = pd.to_numeric(src[cols[0]], errors="coerce").dropna()
        new = new[new.index >= data.index.min()]          # sample starts where the base starts (2005-01)
        old = data[r["code"]].reindex(new.index)
        changed = int(((new - old).abs() > 1e-9).sum() + (old.isna() & new.notna()).sum())
        data = data.reindex(data.index.union(new.index))
        data.loc[new.index, r["code"]] = new
        log.append((r["code"], parsed_csv.split("/")[-1], new.index.min().date(), new.index.max().date(), changed))
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--selection", required=True)
    ap.add_argument("--deflmap", required=True)
    ap.add_argument("--defl-update", nargs="*", default=[], help="NAME:PARSED.csv:column label, e.g. IPC:raw/_parsed_ipc.csv:Índice general")
    ap.add_argument("--update", nargs="*", default=[])
    ap.add_argument("--sources", default=None, help="sources.csv registry")
    ap.add_argument("--names-en", default=None, help="series_names_en.csv (series, name_en)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    data, defl, info = read_baseline(a.baseline)
    for spec in a.defl_update:
        name, path, label = spec.split(":", 2)
        new = pd.read_csv(path, index_col=0, parse_dates=True)[label].dropna()
        new = new[new.index >= data.index.min()]
        defl = defl.reindex(defl.index.union(new.index))
        defl.loc[new.index, name] = new
        print(f"deflator {name}: {new.index.min():%Y-%m} to {new.index.max():%Y-%m} from {path}")
    meta = pd.read_csv(a.meta).set_index("series")
    sel = pd.read_csv(a.selection).set_index("series")
    dmap = pd.read_csv(a.deflmap).set_index("series")["best"]
    codes = list(meta.index)
    data = data[codes]

    log = []
    for pair in a.update:
        cm, parsed = pair.split(":")
        data = apply_update(data, cm, parsed, log)
    data = data.sort_index()
    data = data.loc[: data.dropna(how="all").index.max()]
    data.index.name = "date"

    # ---- METADATA --------------------------------------------------------
    first = data.apply(lambda s: s.first_valid_index())
    last = data.apply(lambda s: s.last_valid_index())
    md = pd.DataFrame({
        "series": codes,
        "name": (pd.read_csv(a.names_en).set_index("series")["name_en"].reindex(codes).fillna(meta.loc[codes, "name"]).values
                 if a.names_en else meta.loc[codes, "name"].values),
        "name_original": meta.loc[codes, "name"].values,
        "name_source": info.reindex(codes)["name_source"].values,
        "source": info.reindex(codes)["source"].values,
        "unit": info.reindex(codes)["unit"].replace({"Indice": "Index", "Flujo": "Flow", "Tasa": "Rate"}).values,
        "freq": meta.loc[codes, "freq"].values,
        "deflator": dmap.reindex(codes).fillna("none").values,
        "months_lag": meta.loc[codes, "months_lag"].values,
        "block_g": meta.loc[codes, "block_g"].values, "block_s": meta.loc[codes, "block_s"].values,
        "block_r": meta.loc[codes, "block_r"].values, "block_l": meta.loc[codes, "block_l"].values,
        "include": sel.reindex(codes)["include"].fillna(1).astype(int).values,
        "exclusion_reason": sel.reindex(codes)["exclusion_reason"].fillna("").values,
        "first_obs": [d.strftime("%Y-%m") if pd.notna(d) else "" for d in first],
        "last_obs": [d.strftime("%Y-%m") if pd.notna(d) else "" for d in last],
    })
    upd = {c: (f, d0, d1) for c, f, d0, d1, _ in log}
    md["last_update_file"] = [upd[c][0] if c in upd else "" for c in codes]
    src = pd.read_csv(a.sources) if a.sources else pd.DataFrame(columns=["source_id", "codes", "url"])
    code2src = {}
    for _, r in src.iterrows():                       # first (current) source listed for a code wins
        for c in str(r["codes"]).split(";"):
            code2src.setdefault(c.strip(), r)
    md["source_id"] = [code2src[c]["source_id"] if c in code2src else "" for c in codes]
    md["source_url"] = [code2src[c]["url"] if c in code2src else "" for c in codes]
    md["months_lag_calendar"] = [code2src[c].get("months_lag_calendar", "") if c in code2src else "" for c in codes]
    num = lambda v: pd.to_numeric(v, errors="coerce")
    md["lag_check"] = ["" if pd.isna(num(v)) else ("OK" if int(num(v)) == int(m) else f"REVIEW: model {int(m)}, calendar {int(num(v))}")
                       for v, m in zip(md["months_lag_calendar"], md["months_lag"])]

    # ---- write -----------------------------------------------------------
    with pd.ExcelWriter(a.out, engine="openpyxl") as xw:
        pd.DataFrame().to_excel(xw, sheet_name="README")
        data.to_excel(xw, sheet_name="DATA")
        defl.loc[: defl.dropna(how="all").index.max()].rename_axis("date").to_excel(xw, sheet_name="DEFLATORS")
        md.to_excel(xw, sheet_name="METADATA", index=False)
        cov = md.groupby("source_id").size() if len(src) else pd.Series(dtype=int)
        src.assign(series_in_base=src["source_id"].map(cov).fillna(0).astype(int)).to_excel(xw, sheet_name="SOURCES", index=False)
    wb = openpyxl.load_workbook(a.out)

    ws = wb["DATA"]
    ws.freeze_panes = "B2"
    ws.column_dimensions["A"].width = 11
    for r in range(2, ws.max_row + 1):
        ws.cell(r, 1).number_format = "yyyy-mm"
    n_missing = 0
    for j, c in enumerate(codes, start=2):
        h = ws.cell(1, j)
        h.fill = HDR; h.font = FB
        h.comment = Comment(f"{md.loc[j-2, 'name']}\nSource: {md.loc[j-2, 'source']} | Unit: {md.loc[j-2, 'unit']}", "build_base_workbook")
        s = data[c]
        if s.notna().any() and md.loc[j - 2, "include"] == 1:
            fv, lv = s.first_valid_index(), s.last_valid_index()
            months = [3, 6, 9, 12] if md.loc[j - 2, "freq"] == "q" else range(1, 13)
            for i, (d, v) in enumerate(s.items(), start=2):
                if fv <= d <= lv and d.month in months and pd.isna(v):
                    ws.cell(i, j).fill = YEL; n_missing += 1
    ws2 = wb["DEFLATORS"]
    for r in range(2, ws2.max_row + 1):
        ws2.cell(r, 1).number_format = "yyyy-mm"
    for c in range(1, 4):
        ws2.cell(1, c).fill = HDR; ws2.cell(1, c).font = FB
    ws3 = wb["METADATA"]
    ws3.freeze_panes = "B2"
    for c in range(1, ws3.max_column + 1):
        ws3.cell(1, c).fill = HDR; ws3.cell(1, c).font = FB
        ws3.column_dimensions[get_column_letter(c)].width = 14
    ws3.column_dimensions["B"].width = 60; ws3.column_dimensions["C"].width = 40

    ws4 = wb["SOURCES"]
    ws4.freeze_panes = "B2"
    for c in range(1, ws4.max_column + 1):
        ws4.cell(1, c).fill = HDR; ws4.cell(1, c).font = FB
        ws4.column_dimensions[get_column_letter(c)].width = 22
    for r in range(2, ws4.max_row + 1):
        for c in range(1, ws4.max_column + 1):
            ws4.cell(r, c).alignment = Alignment(wrap_text=True, vertical="top")
        url_col = [x.value for x in ws4[1]].index("url") + 1
        u = ws4.cell(r, url_col).value
        if u:
            ws4.cell(r, url_col).hyperlink = u; ws4.cell(r, url_col).style = "Hyperlink"
    n_doc = int((md["source_id"] != "").sum())

    rd = wb["README"]
    rd.delete_rows(1, rd.max_row)
    lines = [
        ("Database - El Salvador GDP Nowcasting", None),
        ("Generated", dt.date.today().isoformat()),
        ("", None),
        ("Sheets", None),
        ("DATA", "Raw series as published by the source. Monthly series every month; quarterly series only in Mar/Jun/Sep/Dec. Yellow = missing value within the series sample (to be filled)."),
        ("DEFLATORS", "CPI (IPC) and PPI (IPP) levels (raw). Deflation is done in code, not here."),
        ("SOURCES", "One row per source table: institution, table name (official Spanish title in brackets), download link, frequency, number of series in the table and used by the model, codes, parser, last download, next release and publication lag."),
        ("METADATA", "One row per series: English name, original name, source, unit, frequency, deflator, publication lag (model vs release calendar), DFM blocks, included yes/no and reason, first/last observation, last update file."),
        ("", None),
        ("How to update", None),
        ("1", "Download each table from the link in SOURCES and run the parser listed there (Data/build_base_workbook.py --update ...). Do not add formulas."),
        ("2", "If a definition or source changes, update SOURCES and the code map in Data/source_maps/."),
        ("3", "Run the pipeline: build_panel_from_raw.py -> prepare_data_v2.R -> models."),
        ("", None),
        ("Changes in this version", None),
    ]
    for c, f, d0, d1, n in log:
        lines.append((c, f"{f}: {d0} to {d1}, {n} new or revised values"))
    lines.append(("Missing", f"{n_missing} yellow cells in DATA (included series)."))
    lines.append(("Documented sources", f"{n_doc} of {len(codes)} series have a source and link in SOURCES."))
    for i, (x, y) in enumerate(lines, 1):
        rd.cell(i, 1, x).font = FB if y is None or i == 1 else F
        if y is not None:
            rd.cell(i, 2, y).font = F
            rd.cell(i, 2).alignment = Alignment(wrap_text=True, vertical="top")
    rd.cell(1, 1).font = Font(name="Arial", size=12, bold=True)
    rd.column_dimensions["A"].width = 22; rd.column_dimensions["B"].width = 110
    wb.save(a.out)
    print(f"{a.out}: DATA {data.shape}, {n_missing} missing cells flagged, {len(log)} series updated")


if __name__ == "__main__":
    main()
