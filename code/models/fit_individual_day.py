"""Individual-day model: probability of an outcome on a given postpartum day vs that same day's heat (no lags).

Sample: deliveries discharged May–August (commercial or managed Medicaid), follow-up days 1–60, so every day falls
in May–October. One observation per mother-day (73,982,640). Linear probability model, outcome per 10,000:
    y_it (×10,000) = Σ_payer β_payer · heat_zt · 1[payer] + payer + age group + race/ethnicity + fixed effects
heat_zt (ZIP3 z, date t): dT (Tmax − ZIP3 Q95, °C, linear), hot (1[dT > 0]) or hinge (max(dT, 0)).

Because heat and all covariates are constant within ZIP3 × date × payer × age group × race/ethnicity cells, the
model is fitted on those cells (frequency weights = mother-days, outcome = cell rate). Point estimates and clustered
SEs equal those of the mother-day regression. Fixed effects are removed by weighted alternating projections and the
regression solved directly (pyfixest ran out of memory on the 12 million cells); CRV1 SEs with G/(G−1) correction. Days since discharge, where controlled, enters as the cell's mean expected rate
from the national day-since-discharge curve (linear in the individual-level expected rate).

Fixed-effect specifications (year, month and year-month refer to the calendar date of the day):
  A  ZIP3 + year                                   specified
  B  ZIP3 + year + month
  C  payer-specific ZIP3, year, month
  D  payer-specific ZIP3 × month + year-month
  E  D + days since discharge
  F  payer-specific ZIP3 × year-month + division × date + days since discharge   (closest to the daily panel model)
SEs clustered by ZIP3 (state alongside).

Usage: python fit_individual_day.py [outcome] [specs] [horizon]   (outcome_events label, default complication;
       specs = letters to run, e.g. A or ACE, default all; horizon k > 0 replaces the same-day outcome with
       any event on days t+1 … t+k, still regressed on day t's heat; default 0 = same day)
Writes outputs/individual_day_<outcome>_cells.parquet and outputs/individual_day_<outcome>_results.csv.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from fit_heatwave_event_study import zip3_geography

PROJECT = Path(__file__).resolve().parents[2]
import duckdb  # noqa: E402

DB = PROJECT / "outputs" / "cohort" / "postpartum.duckdb"
ZIP3_DAILY = PROJECT / "outputs" / "weather" / "tract_zip3_weights_032023"
OUT = PROJECT / "outputs"
WINDOW = 60
MONTHS = (5, 6, 7, 8)
PAYERS = ["commercial", "medicaid"]
EXPOSURES = ["dT", "hot", "hinge"]
COVARIATES = ["C(payer)", "C(age_group)", "C(race_eth)"]
SPECS = {
    "A specified: ZIP3 + year FE": ("zip3 + year", False),
    "B ZIP3 + year + month FE": ("zip3 + year + month", False),
    "C payer-specific ZIP3, year, month FE": ("zip3^payer + year^payer + month^payer", False),
    "D payer-specific ZIP3 × month + year-month FE": ("zip3^month^payer + ym^payer", False),
    "E D + days since discharge": ("zip3^month^payer + ym^payer", True),
    "F payer-specific ZIP3 × year-month + division × date + days since discharge": ("zip3^ym^payer + division^date", True),
}


def build(outcome, horizon=0, group_file=None, group_col=None):
    """Mother-day cells. With group_file/group_col, a delivery-level column (parquet keyed by delivery_id) is
    added to the cell key as `grp`, and deliveries without a value are dropped."""
    con = duckdb.connect()
    con.execute("SET threads=16")
    con.execute("SET memory_limit='12GB'")
    con.execute(f"ATTACH '{DB.as_posix()}' AS a (READ_ONLY)")
    n = con.execute("SELECT count(*) FROM a.primary_cohort").fetchone()[0]
    return con.execute(f"""
        WITH ev0 AS (SELECT DISTINCT delivery_id, day FROM a.outcome_events
                     WHERE outcome = '{outcome}' AND day <= {WINDOW + horizon}),
        -- horizon 0: event on the day itself; horizon k: any event on days t+1 … t+k (flag moved back to day t)
        ev AS ({'SELECT * FROM ev0 WHERE day <= ' + str(WINDOW) if not horizon else
                f'SELECT DISTINCT e.delivery_id, e.day - o.off AS day FROM ev0 e, range(1, {horizon + 1}) o(off) '
                f'WHERE e.day - o.off BETWEEN 1 AND {WINDOW}'}),
        curve AS (SELECT k.day, coalesce(count(ev.delivery_id), 0) * 1.0 / {n} AS r
                  FROM range(1, {WINDOW + 1}) k(day) LEFT JOIN ev USING (day) GROUP BY k.day),
        d AS (SELECT delivery_id, zip3, discharge, {f'g.{group_col} AS grp,' if group_file else ''}
                     CASE WHEN pay_type = 'COMMERCIAL' THEN 'commercial' ELSE 'medicaid' END AS payer,
                     CASE WHEN age < 20 THEN '<20' WHEN age < 25 THEN '20-24' WHEN age < 30 THEN '25-29'
                          WHEN age < 35 THEN '30-34' WHEN age < 40 THEN '35-39' ELSE '40+' END AS age_group,
                     CASE WHEN ethnicity = 'HISPANIC' THEN 'Hispanic' WHEN coalesce(race, 'UNKNOWN') = 'UNKNOWN'
                          THEN 'Unknown' ELSE 'NH ' || race END AS race_eth
              FROM a.analysis_covariates
              {f"JOIN read_parquet('{Path(group_file).as_posix()}') g USING (delivery_id)" if group_file else ''}
              WHERE month(discharge) IN {MONTHS} AND pay_type IN ('COMMERCIAL', 'MANAGED MEDICAID')),
        clim AS (SELECT z.zip3, CAST(z.date AS DATE) AS date, z.tmax_c - t.q95 AS dT
                 FROM read_parquet('{ZIP3_DAILY.as_posix()}/prism_zip3_daily_202*.parquet') z
                 JOIN read_csv('{(OUT / 'zip3_thresholds.csv').as_posix()}', types={{'zip3': 'VARCHAR'}}) t USING (zip3)),
        days AS (SELECT d.*, CAST(k.day AS BIGINT) AS day, d.discharge + CAST(k.day AS INTEGER) AS date
                 FROM d CROSS JOIN (SELECT range AS day FROM range(1, {WINDOW + 1})) k)
        SELECT p.zip3, p.date, p.payer, p.age_group, p.race_eth, {'p.grp,' if group_file else ''}
               count(*) AS n, sum((ev.delivery_id IS NOT NULL)::INT) AS y, sum(c.r) AS x, any_value(clim.dT) AS dT
        FROM days p
        JOIN curve c ON c.day = p.day
        JOIN clim ON clim.zip3 = p.zip3 AND clim.date = p.date
        LEFT JOIN ev ON ev.delivery_id = p.delivery_id AND ev.day = p.day
        GROUP BY ALL""").df()


def codes(d, cols):
    """Integer codes for the interaction of one or more categorical columns."""
    c = np.zeros(len(d), dtype=np.int64)
    for col in cols:
        k, uniq = pd.factorize(d[col])
        c = c * (len(uniq) + 1) + k
    return pd.factorize(c)[0]


def demean(M, w, groups, tol=1e-10, max_iter=5000):
    """Weighted alternating projections: remove every fixed-effect dimension from each column of M."""
    M = M.copy()
    sw = [np.bincount(g, weights=w) for g in groups]
    scale = np.abs(M).max(axis=0) + 1e-12
    for _ in range(max_iter):
        shift = 0.0
        for g, s in zip(groups, sw):
            for j in range(M.shape[1]):
                mean = np.bincount(g, weights=w * M[:, j]) / s
                M[:, j] -= mean[g]
                shift = max(shift, np.abs(mean).max() / scale[j])
        if shift < tol:
            break
    return M


def wls_cluster(X, y, w, clusters):
    """Weighted least squares on demeaned data; CRV1 covariance for each clustering (frequency weights)."""
    XtWX = X.T @ (X * w[:, None])
    inv = np.linalg.inv(XtWX)
    b = inv @ (X.T @ (w * y))
    score = X * (w * (y - X @ b))[:, None]
    n, k = w.sum(), X.shape[1]
    out = {}
    for name, g in clusters.items():
        G = g.max() + 1
        S = np.column_stack([np.bincount(g, weights=score[:, j], minlength=G) for j in range(k)])
        adj = G / (G - 1) * (n - 1) / (n - k)
        out[name] = adj * inv @ (S.T @ S) @ inv
    return b, out


def main():
    warnings.filterwarnings("ignore")
    t0 = time.time()
    outcome = sys.argv[1] if len(sys.argv) > 1 else "complication"
    letters = sys.argv[2] if len(sys.argv) > 2 else "".join(k[0] for k in SPECS)
    horizon = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    tag = outcome + (f"_next{horizon}" if horizon else "")
    path = OUT / f"individual_day_{tag}_cells.parquet"
    if not path.exists():
        build(outcome, horizon).to_parquet(path, index=False)
    d = pd.read_parquet(path)
    d["zip3"] = d.zip3.astype(str)
    d["date"] = pd.to_datetime(d.date)
    d = d.merge(zip3_geography()[["zip3", "state", "division"]], on="zip3", how="inner")
    d["rate"] = 1e4 * d.y / d.n
    d["expected"] = 1e4 * d.x / d.n
    d["hot"] = (d.dT > 0).astype(float)
    d["hinge"] = d.dT.clip(lower=0)
    d["year"] = d.date.dt.year.astype(str)
    d["month"] = d.date.dt.month.astype(str)
    d["ym"] = d.date.dt.strftime("%Y-%m")
    d["date"] = d.date.dt.strftime("%Y-%m-%d")
    base = d.groupby("payer").apply(lambda g: 1e4 * g.y.sum() / g.n.sum())
    print(f"{len(d):,} cells, {d.n.sum():,} mother-days, {d.y.sum():,} events; per 10,000 mother-days "
          f"{base.round(3).to_dict()}; share of days above threshold {np.average(d.hot, weights=d.n):.3f} "
          f"({time.time() - t0:.0f}s)", flush=True)

    w = d.n.to_numpy(np.float64)
    y = d.rate.to_numpy(np.float64)
    exposure_cols = {f"{e}|{p}": (d[e] * (d.payer == p)).to_numpy(np.float64) for e in EXPOSURES for p in PAYERS}
    covariates = pd.get_dummies(d[["payer", "age_group", "race_eth"]], drop_first=True, dtype=np.float64)
    clusters = {c: pd.factorize(d[c])[0] for c in ["zip3", "state"]}
    rows = []
    for spec, (fe, dsd) in ((k, v) for k, v in SPECS.items() if k[0] in letters):
        groups = [codes(d, term.split("^")) for term in fe.split(" + ")]
        names = list(exposure_cols) + list(covariates.columns) + (["expected"] if dsd else [])
        X = np.column_stack([*exposure_cols.values(), covariates.to_numpy(),
                             *([d.expected.to_numpy(np.float64)] if dsd else [])])
        both = demean(np.column_stack([y, X]), w, groups)
        yd, Xd = both[:, 0], both[:, 1:]
        del both
        keep_cov = [j for j, nm in enumerate(names) if "|" not in nm and (w * Xd[:, j] ** 2).sum() > 1e-8 * (w * X[:, j] ** 2).sum()]
        for exposure in EXPOSURES:
            cols = [names.index(f"{exposure}|{p}") for p in PAYERS] + keep_cov
            b, vcovs = wls_cluster(Xd[:, cols], yd, w, clusters)
            for cluster, v in vcovs.items():
                ests = {p: (b[i], v[i, i] ** 0.5) for i, p in enumerate(PAYERS)}
                ests["commercial_minus_medicaid"] = (b[0] - b[1], (v[0, 0] + v[1, 1] - 2 * v[0, 1]) ** 0.5)
                for g, (est, se) in ests.items():
                    rows.append(dict(outcome=outcome, spec=spec, exposure=exposure, cluster=cluster, group=g,
                                     estimate_per_10k=est, se=se, ci_low=est - 1.96 * se, ci_high=est + 1.96 * se,
                                     p=2 * (1 - norm.cdf(abs(est / se))), baseline_per_10k=base.get(g)))
        del Xd
        print(f"{spec} ({time.time() - t0:.0f}s)", flush=True)
    res = pd.DataFrame(rows)
    res["relative_pct"] = 100 * res.estimate_per_10k / res.baseline_per_10k
    res["horizon"] = horizon
    res.to_csv(OUT / f"individual_day_{tag}_results.csv", index=False)
    for cl in ["zip3", "state"]:
        r = res[res.cluster == cl].copy()
        r["ci"] = r.apply(lambda x: f"{x.estimate_per_10k:+.3f} ({x.ci_low:+.3f}, {x.ci_high:+.3f}) p={x.p:.3f}", axis=1)
        print(f"== clustered by {cl}")
        print(r.pivot_table(index=["spec", "exposure"], columns="group", values="ci", aggfunc="first", sort=False)
              .to_string())
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
