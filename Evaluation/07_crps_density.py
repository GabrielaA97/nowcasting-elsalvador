"""
07_crps_density.py
Density evaluation of the y/y GDP nowcasts: CRPS, interval coverage and
Diebold-Mariano tests on CRPS differences.

Predictive density for every model: Gaussian centred on the y/y nowcast
(vintage 0) with standard deviation equal to the root mean squared y/y error
the same model made on quarters whose GDP had already been published at the
nowcast date (quarters <= t-1), excluding the COVID quarters 2020Q1-2021Q2
(their errors would inflate the spread for years). At least MIN_PAST errors are
required, so the density sample starts in 2022Q3. This treats all models alike
(ML models give no variance of their own) and uses no future information.

CRPS of N(mu, s) at y (Gneiting & Raftery 2007):
    s * [ z(2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi) ],  z = (y - mu)/s
Lower is better; same units as GDP growth (pp). For a point forecast CRPS
reduces to the absolute error.

Usage
-----
python Evaluation/07_crps_density.py <all_nowcasts_yoy.csv> <out_dir>
  (all_nowcasts_yoy.csv is written by 05_final_comparison.py)

Author : Gabriela Aquino
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, t as tdist

COVID = (pd.Timestamp("2020-03-01"), pd.Timestamp("2021-06-01"))
MIN_PAST = 4
PERIODS = {"2022T3-2026T2": "2022-09-01", "Recientes 2024T3-": "2024-09-01"}


def crps_normal(y, mu, s):
    z = (y - mu) / s
    return s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def dm_hln(d, h=1):
    """Diebold-Mariano with Harvey-Leybourne-Newbold correction; d = loss_a - loss_b."""
    d = np.asarray(d, float); n = len(d)
    dbar = d.mean(); g0 = ((d - dbar) ** 2).mean()
    stat = dbar / np.sqrt(g0 / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return stat, 2 * (1 - tdist.cdf(abs(stat), df=n - 1))


def main(path, out):
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(path, parse_dates=["date"])
    df["err"] = df["yoy"] - df["yoy_actual"]
    rows = []
    for lab, g in df.groupby("label"):
        g = g.sort_values("date").set_index("date")
        for d in g.index:
            past = g.loc[(g.index <= d - pd.DateOffset(months=3)) &
                         ~((g.index >= COVID[0]) & (g.index <= COVID[1])), "err"].dropna()
            if len(past) < MIN_PAST or pd.isna(g.loc[d, "yoy_actual"]):
                continue
            mu, y = g.loc[d, "yoy"], g.loc[d, "yoy_actual"]
            s = np.sqrt(np.mean(past ** 2))
            rows.append({"label": lab, "date": d, "mu": mu, "sd": s, "y": y,
                         "crps": crps_normal(y, mu, s), "abs_err": abs(y - mu),
                         "in68": abs(y - mu) <= norm.ppf(0.84) * s,
                         "in90": abs(y - mu) <= norm.ppf(0.95) * s})
    ev = pd.DataFrame(rows)
    ev.to_csv(out / "density_by_quarter.csv", index=False)

    tab = []
    for lab, g in ev.groupby("label"):
        r = {"Modelo": lab}
        for per, s in PERIODS.items():
            h = g[g["date"] >= s]
            r[f"CRPS {per}"] = h["crps"].mean()
            r[f"MAE {per}"] = h["abs_err"].mean()
        h = g[g["date"] >= PERIODS["2022T3-2026T2"]]
        r["Cobertura 68%"] = h["in68"].mean() * 100
        r["Cobertura 90%"] = h["in90"].mean() * 100
        r["Desv. típica media"] = h["sd"].mean()
        r["n"] = len(h)
        tab.append(r)
    tab = pd.DataFrame(tab).set_index("Modelo").sort_values("CRPS 2022T3-2026T2")

    # DM on CRPS vs the best model and vs AR (BIC)
    P = ev[ev["date"] >= PERIODS["2022T3-2026T2"]].pivot(index="date", columns="label", values="crps").dropna(axis=1)
    best = tab.index[0]
    for ref in [best, "AR (BIC)"]:
        if ref not in P:
            continue
        tab[f"DM p vs {ref}"] = [np.nan if m == ref or m not in P else dm_hln(P[m] - P[ref])[1] for m in tab.index]
    tab.round(3).to_csv(out / "crps_ranking.csv")
    pd.set_option("display.width", 250)
    print(tab.round(2).to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
