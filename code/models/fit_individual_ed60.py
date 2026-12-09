"""Individual-level model: any ED visit in days 1–60 after discharge vs postpartum heat (one row per delivery).

Specified model (linear probability model, primary cohort):
    any_ED_60 (×100, percentage points) = β · heat + payer + age group + race/ethnicity + FE(ZIP3) + FE(discharge year)
Heat over days 1–60 at the residential ZIP3 (ΔT = Tmax − ZIP3 Q95 of May–September Tmax, 1988–2017):
    mean_dT     mean daily ΔT (°C), the specified exposure
    deg_days    Σ max(ΔT, 0), degree-days above the local threshold
    hot_days    number of days with ΔT > 0
Comparison specifications add discharge-month FE (seasonality) or replace ZIP3 + year with ZIP3 × discharge-month
+ discharge year-month FE (same place and season in other years). SEs clustered by ZIP3 and, separately, by state.

Writes outputs/individual_ed60.parquet and outputs/individual_ed60_results.csv.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf

PROJECT = Path(__file__).resolve().parents[2]
import duckdb  # noqa: E402

DB = PROJECT / "outputs" / "cohort" / "postpartum.duckdb"
ZIP3_DAILY = PROJECT / "outputs" / "weather" / "tract_zip3_weights_032023"
OUT = PROJECT / "outputs"
WINDOW = 60
COVARIATES = ["C(pay_type)", "C(age_group)", "C(race_eth)"]
EXPOSURES = ["mean_dT", "deg_days", "hot_days"]
SPECS = {
    "specified: ZIP3 + year FE": "zip3 + year",
    "+ discharge-month FE": "zip3 + year + month",
    "ZIP3 × month + year-month FE": "zip3^month + ym",
}


def build():
    con = duckdb.connect()
    con.execute("SET threads=16")
    con.execute("SET memory_limit='12GB'")
    con.execute(f"ATTACH '{DB.as_posix()}' AS a (READ_ONLY)")
    con.execute(f"""
        CREATE TEMP TABLE clim AS
        SELECT z.zip3, CAST(z.date AS DATE) AS date, z.tmax_c - t.q95 AS dT
        FROM read_parquet('{ZIP3_DAILY.as_posix()}/prism_zip3_daily_202*.parquet') z
        JOIN read_csv('{(OUT / 'zip3_thresholds.csv').as_posix()}', types={{'zip3': 'VARCHAR'}}) t USING (zip3)""")
    return con.execute(f"""
        WITH heat AS (
            SELECT c.delivery_id, avg(k.dT) AS mean_dT, sum(greatest(k.dT, 0)) AS deg_days,
                   sum((k.dT > 0)::INT) AS hot_days, count(*) AS n_days
            FROM a.analysis_covariates c, range(1, {WINDOW + 1}) r(d)
            JOIN clim k ON k.zip3 = c.zip3 AND k.date = c.discharge + CAST(r.d AS INTEGER)
            GROUP BY c.delivery_id),
        ed AS (SELECT DISTINCT delivery_id FROM a.outcome_events WHERE outcome = 'ed_visit' AND day <= {WINDOW})
        SELECT c.delivery_id, c.zip3, c.state, c.discharge, c.age, c.pay_type, c.race, c.ethnicity,
               (ed.delivery_id IS NOT NULL)::INT AS any_ed60, h.mean_dT, h.deg_days, h.hot_days, h.n_days
        FROM a.analysis_covariates c JOIN heat h USING (delivery_id) LEFT JOIN ed USING (delivery_id)""").df()


def add_outcome(d, outcome):
    """Add any_<outcome>60 (0/1): a qualifying encounter in days 1–60 (outcome_events labels, e.g. 'complication')."""
    con = duckdb.connect()
    con.execute(f"ATTACH '{DB.as_posix()}' AS a (READ_ONLY)")
    ids = con.execute(f"""SELECT DISTINCT delivery_id FROM a.outcome_events
                          WHERE outcome = '{outcome}' AND day <= {WINDOW}""").df().delivery_id
    d[f"any_{outcome}60"] = d.delivery_id.isin(ids).astype(int)
    return d


def prepare(d):
    d = d[d.n_days == WINDOW].copy()
    d["any_ed60"] = 100 * d.any_ed60
    d["age_group"] = pd.cut(d.age, [0, 19, 24, 29, 34, 39, 99],
                            labels=["<20", "20-24", "25-29", "30-34", "35-39", "40+"]).astype(str)
    race = d.race.fillna("UNKNOWN")
    d["race_eth"] = np.where(d.ethnicity == "HISPANIC", "Hispanic",
                             np.where(race == "UNKNOWN", "Unknown", "NH " + race.str.title()))
    d["discharge"] = pd.to_datetime(d.discharge)
    d["year"] = d.discharge.dt.year.astype(str)
    d["month"] = d.discharge.dt.month.astype(str)
    d["ym"] = d.discharge.dt.strftime("%Y-%m")
    d["zip3"] = d.zip3.astype(str)
    return d


def main():
    warnings.filterwarnings("ignore")
    t0 = time.time()
    path = OUT / "individual_ed60.parquet"
    if not path.exists():
        build().to_parquet(path, index=False)
    d = prepare(pd.read_parquet(path))
    print(f"{len(d):,} deliveries; any ED in 60 days {d.any_ed60.mean():.2f}% ({time.time() - t0:.0f}s)", flush=True)
    print(d[EXPOSURES].describe().round(2).to_string(), flush=True)

    rows = []
    for spec, fe in SPECS.items():
        for exposure in EXPOSURES:
            m = pf.feols(f"any_ed60 ~ {exposure} + {' + '.join(COVARIATES)} | {fe}", data=d, vcov={"CRV1": "zip3"})
            for cluster in ["zip3", "state"]:
                if cluster == "state":
                    m.vcov({"CRV1": "state"})
                est, se = m.coef()[exposure], m.se()[exposure]
                rows.append(dict(spec=spec, exposure=exposure, cluster=cluster, estimate_pp=est, se=se,
                                 ci_low=est - 1.96 * se, ci_high=est + 1.96 * se,
                                 p=2 * (1 - __import__("scipy").stats.norm.cdf(abs(est / se))),
                                 sd_exposure=d[exposure].std(), baseline_pct=d.any_ed60.mean(), n=m._N))
            if spec.startswith("specified") and exposure == "mean_dT":
                m.vcov({"CRV1": "zip3"})
                coefs = pd.DataFrame({"estimate_pp": m.coef(), "se": m.se()})
                coefs.to_csv(OUT / "individual_ed60_specified_coefficients.csv")
                print(coefs.round(3).to_string(), flush=True)
            print(f"{spec} {exposure} ({time.time() - t0:.0f}s)", flush=True)
    res = pd.DataFrame(rows)
    res["relative_pct"] = 100 * res.estimate_pp / res.baseline_pct
    res.to_csv(OUT / "individual_ed60_results.csv", index=False)
    print(res[["spec", "exposure", "cluster", "estimate_pp", "ci_low", "ci_high", "p", "relative_pct", "sd_exposure"]]
          .round(3).to_string(index=False))
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
