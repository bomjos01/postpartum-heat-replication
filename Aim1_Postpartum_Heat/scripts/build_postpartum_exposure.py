"""Assign residential ZIP3 to each delivery and summarize postpartum heat exposure.

Steps:
  1. ZIP3 heat thresholds: 90th/95th/99th percentiles of warm-season (May–September) daily Tmax,
     1988–2017, from the ZIP3 PRISM series (build_zip3_daily_prism.py).
  2. Residential ZIP3 at discharge from patient_geo (record whose date range covers discharge).
     Deliveries with no ZIP3, conflicting ZIP3s, or a ZIP3 outside the contiguous US are excluded.
  3. Postpartum person-days: days 1–90 after discharge, each assigned ZIP3 Tmax and
     ΔT = Tmax − ZIP3 Q95.

Reads analysis_heat/claims.duckdb read-only. Writes to Aim1_Postpartum_Heat/outputs/:
  zip3_thresholds.csv           ZIP3 Q90/Q95/Q99 (°C)
  delivery_exposure.parquet     one row per analytic delivery
  exposure_by_state.csv         share of deliveries exposed, by state
  exposure_by_month.csv         share exposed, by discharge month
  dT_histogram.csv              person-days by 0.5 °C ΔT bin
  exposure_summary.json         cohort flow and headline numbers

Note: the continuous-enrollment criterion is not yet applied (cohort is preliminary).
"""
import json
import sys
import tempfile
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
WH_AHN = PROJECT.parent
import duckdb  # noqa: E402

CLAIMS_DB = WH_AHN / "analysis_heat" / "claims.duckdb"
ZIP3_DAILY = WH_AHN / "climate_zip3" / "tract_zip3_weights_032023"
OUT = PROJECT / "outputs"
FOLLOWUP_DAYS = 90
BASELINE = (1988, 2017)
NONCONTIGUOUS = ("AK", "HI")
ABSOLUTE_C = 35.0      # absolute heat definition (95 °F), complementing the local Q95 threshold
HEATWAVE_DAYS = 3      # a heatwave = at least this many consecutive days above the local Q95


def main():
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    con = duckdb.connect()
    con.execute("SET threads=16")
    con.execute("SET memory_limit='12GB'")
    con.execute(f"SET temp_directory='{(Path(tempfile.gettempdir()) / 'duckdb_aim1_spill').as_posix()}'")
    con.execute(f"ATTACH '{CLAIMS_DB.as_posix()}' AS c (READ_ONLY)")
    con.execute(f"CREATE TABLE zip3_daily AS SELECT * FROM read_parquet('{ZIP3_DAILY.as_posix()}/*.parquet')")

    con.execute(f"""
        CREATE TABLE thresholds AS
        SELECT zip3,
               quantile_cont(tmax_c, 0.90) AS q90,
               quantile_cont(tmax_c, 0.95) AS q95,
               quantile_cont(tmax_c, 0.99) AS q99,
               count(*) AS baseline_days
        FROM zip3_daily
        WHERE year(date) BETWEEN {BASELINE[0]} AND {BASELINE[1]} AND month(date) BETWEEN 5 AND 9
        GROUP BY zip3""")
    con.execute(f"COPY thresholds TO '{(OUT / 'zip3_thresholds.csv').as_posix()}' (HEADER)")

    # Residential ZIP3 on the discharge date
    con.execute(f"""
        CREATE TABLE delivery_zip3 AS
        SELECT d.delivery_id, d.hvid, d.admit, d.discharge, d.state, d.year_of_birth,
               count(DISTINCT g.zip3) AS n_zip3, min(g.zip3) AS zip3
        FROM c.eligible_deliveries d
        LEFT JOIN c.patient_geo g
          ON d.hvid = g.hvid AND d.discharge BETWEEN g.date_start AND g.date_end AND g.zip3 IS NOT NULL
        WHERE d.state NOT IN {NONCONTIGUOUS}
        GROUP BY ALL""")
    flow = dict(
        eligible_deliveries=con.execute("SELECT count(*) FROM c.eligible_deliveries").fetchone()[0],
        contiguous_us=con.execute("SELECT count(*) FROM delivery_zip3").fetchone()[0],
        missing_zip3=con.execute("SELECT count(*) FROM delivery_zip3 WHERE n_zip3 = 0").fetchone()[0],
        conflicting_zip3=con.execute("SELECT count(*) FROM delivery_zip3 WHERE n_zip3 > 1").fetchone()[0],
        zip3_without_climate=con.execute("""SELECT count(*) FROM delivery_zip3
            WHERE n_zip3 = 1 AND zip3 NOT IN (SELECT zip3 FROM thresholds)""").fetchone()[0],
    )
    con.execute("""CREATE TABLE analytic AS SELECT d.*, t.q90, t.q95, t.q99 FROM delivery_zip3 d
                   JOIN thresholds t USING (zip3) WHERE d.n_zip3 = 1""")
    flow["analytic_deliveries"], flow["analytic_mothers"] = con.execute(
        "SELECT count(*), count(DISTINCT hvid) FROM analytic").fetchone()
    print(json.dumps(flow, indent=2), f"({time.time() - t0:.0f}s)", flush=True)

    # Person-days 1..90 after discharge, joined to ZIP3 Tmax
    person_days = f"""
        SELECT a.delivery_id, a.zip3, a.state, a.discharge, a.q90, a.q95, a.q99,
               z.tmax_c, z.tmax_c - a.q95 AS dT
        FROM analytic a, range(1, {FOLLOWUP_DAYS + 1}) r(k)
        JOIN zip3_daily z ON z.zip3 = a.zip3 AND z.date = a.discharge + CAST(r.k AS INTEGER)"""
    con.execute(f"""
        CREATE TABLE exposure_days AS
        SELECT delivery_id, zip3, state, discharge,
               count(*) AS followup_days,
               sum((tmax_c > q90)::INT) AS days_above_q90,
               sum((tmax_c > q95)::INT) AS days_above_q95,
               sum((tmax_c > q99)::INT) AS days_above_q99,
               sum(greatest(dT, 0)) AS degree_days_q95,
               sum((tmax_c >= {ABSOLUTE_C})::INT) AS days_ge_abs,
               max(dT) AS max_dT, avg(dT) AS mean_dT
        FROM ({person_days}) GROUP BY ALL""")

    # Consecutive above-threshold runs (gaps and islands on follow-up day k)
    con.execute(f"""
        CREATE TABLE runs AS
        WITH above AS (
            SELECT a.delivery_id, r.k,
                   r.k - row_number() OVER (PARTITION BY a.delivery_id ORDER BY r.k) AS island
            FROM analytic a, range(1, {FOLLOWUP_DAYS + 1}) r(k)
            JOIN zip3_daily z ON z.zip3 = a.zip3 AND z.date = a.discharge + CAST(r.k AS INTEGER)
            WHERE z.tmax_c > a.q95),
        islands AS (SELECT delivery_id, island, count(*) AS run_len FROM above GROUP BY ALL)
        SELECT delivery_id, max(run_len) AS longest_run,
               sum(CASE WHEN run_len >= {HEATWAVE_DAYS} THEN run_len ELSE 0 END) AS heatwave_days
        FROM islands GROUP BY delivery_id""")
    con.execute("""
        CREATE TABLE delivery_exposure AS
        SELECT e.*, coalesce(r.longest_run, 0) AS longest_run, coalesce(r.heatwave_days, 0) AS heatwave_days,
               CASE WHEN e.days_above_q95 = 0 THEN '0'
                    WHEN e.days_above_q95 <= 4 THEN '1-4'
                    WHEN e.days_above_q95 <= 9 THEN '5-9'
                    ELSE '10+' END AS exposure_tier
        FROM exposure_days e LEFT JOIN runs r USING (delivery_id)""")
    con.execute(f"COPY delivery_exposure TO '{(OUT / 'delivery_exposure.parquet').as_posix()}' (FORMAT parquet)")
    print(f"delivery_exposure built ({time.time() - t0:.0f}s)", flush=True)

    # Summaries describe the primary analytic cohort once build_outcomes.py has defined it
    # (the parquet above keeps every delivery because build_outcomes.py starts from it).
    primary_ids = OUT / "primary_cohort_ids.parquet"
    if primary_ids.exists():
        keep = f"SELECT delivery_id FROM read_parquet('{primary_ids.as_posix()}')"
        con.execute(f"DELETE FROM analytic WHERE delivery_id NOT IN ({keep})")
        con.execute(f"DELETE FROM delivery_exposure WHERE delivery_id NOT IN ({keep})")
    summary_cohort = dict(zip(["name", "deliveries", "mothers"],
                              ["primary" if primary_ids.exists() else "all"]
                              + list(con.execute("SELECT count(*), count(DISTINCT hvid) FROM analytic").fetchone())))
    print("summaries describe:", summary_cohort, flush=True)

    con.execute(f"""COPY (SELECT floor(dT * 2) / 2 AS dT_bin, count(*) AS person_days
                          FROM ({person_days}) GROUP BY 1 ORDER BY 1)
                    TO '{(OUT / 'dT_histogram.csv').as_posix()}' (HEADER)""")
    con.execute(f"""COPY (SELECT state, count(*) AS deliveries,
                                 avg((days_above_q95 > 0)::INT) AS share_exposed,
                                 avg(days_above_q95) AS mean_days_above,
                                 avg((days_ge_abs > 0)::INT) AS share_exposed_abs
                          FROM delivery_exposure GROUP BY state ORDER BY share_exposed DESC)
                    TO '{(OUT / 'exposure_by_state.csv').as_posix()}' (HEADER)""")
    con.execute(f"""COPY (SELECT month(discharge) AS discharge_month, count(*) AS deliveries,
                                 avg((days_above_q95 > 0)::INT) AS share_exposed,
                                 avg(days_above_q95) AS mean_days_above
                          FROM delivery_exposure GROUP BY 1 ORDER BY 1)
                    TO '{(OUT / 'exposure_by_month.csv').as_posix()}' (HEADER)""")

    q = lambda sql: con.execute(sql).fetchone()
    summary = dict(flow=flow, summary_cohort=summary_cohort)
    summary["followup_complete_share"] = q("SELECT avg((followup_days = 90)::INT) FROM delivery_exposure")[0]
    summary["person_days"] = q("SELECT sum(followup_days) FROM delivery_exposure")[0]
    summary["share_exposed_q90"], summary["share_exposed_q95"], summary["share_exposed_q99"] = q(
        """SELECT avg((days_above_q90 > 0)::INT), avg((days_above_q95 > 0)::INT), avg((days_above_q99 > 0)::INT)
           FROM delivery_exposure""")
    summary["days_above_q95_among_exposed"] = dict(zip(
        ["mean", "median", "p90", "max"],
        q("""SELECT avg(days_above_q95), quantile_cont(days_above_q95, 0.5), quantile_cont(days_above_q95, 0.9),
                    max(days_above_q95) FROM delivery_exposure WHERE days_above_q95 > 0""")))
    summary["share_person_days_above_q95"] = q(
        "SELECT sum(days_above_q95) / sum(followup_days) FROM delivery_exposure")[0]
    summary["thresholds_q95"] = dict(zip(
        ["zip3", "min", "p5", "median", "p95", "max"],
        q("""SELECT count(*), min(q95), quantile_cont(q95, 0.05), median(q95), quantile_cont(q95, 0.95), max(q95)
             FROM thresholds WHERE zip3 IN (SELECT DISTINCT zip3 FROM analytic)""")))
    summary["dT_above_threshold"] = dict(zip(
        ["median", "p90", "p99", "max"],
        q(f"""SELECT median(dT), quantile_cont(dT, 0.9), quantile_cont(dT, 0.99), max(dT)
              FROM ({person_days}) WHERE dT > 0""")))
    # Warming since the baseline: share of warm-season ZIP3-days above the 1988–2017 Q95
    # (5% by construction in the baseline period)
    summary["warm_season_share_above_q95"] = dict(con.execute(f"""
        SELECT CASE WHEN year(z.date) <= {BASELINE[1]} THEN 'baseline' ELSE 'study' END,
               avg((z.tmax_c > t.q95)::INT)
        FROM zip3_daily z JOIN thresholds t USING (zip3)
        WHERE month(z.date) BETWEEN 5 AND 9
          AND (year(z.date) BETWEEN {BASELINE[0]} AND {BASELINE[1]} OR year(z.date) BETWEEN 2021 AND 2024)
        GROUP BY 1""").fetchall())
    # Cumulative exposure: dose tiers, heat degree-days, heatwaves, absolute heat
    summary["absolute_threshold_c"] = ABSOLUTE_C
    summary["heatwave_min_days"] = HEATWAVE_DAYS
    summary["exposure_tiers"] = dict(con.execute(
        "SELECT exposure_tier, count(*) / sum(count(*)) OVER () FROM delivery_exposure GROUP BY 1").fetchall())
    summary["degree_days_among_exposed"] = dict(zip(
        ["median", "p90", "max"],
        q("""SELECT median(degree_days_q95), quantile_cont(degree_days_q95, 0.9), max(degree_days_q95)
             FROM delivery_exposure WHERE days_above_q95 > 0""")))
    summary["share_with_heatwave"] = q("SELECT avg((heatwave_days > 0)::INT) FROM delivery_exposure")[0]
    summary["longest_run_among_exposed"] = dict(zip(
        ["median", "p90", "max"],
        q("""SELECT median(longest_run), quantile_cont(longest_run, 0.9), max(longest_run)
             FROM delivery_exposure WHERE days_above_q95 > 0""")))
    summary["share_exposed_abs"] = q("SELECT avg((days_ge_abs > 0)::INT) FROM delivery_exposure")[0]
    summary["corr_days_relative_absolute"] = q(
        "SELECT corr(days_above_q95, days_ge_abs) FROM delivery_exposure")[0]
    summary["state_share_exposed_range"] = q(
        f"SELECT min(share_exposed), max(share_exposed) FROM read_csv('{(OUT / 'exposure_by_state.csv').as_posix()}')")
    summary["seconds"] = round(time.time() - t0)
    (OUT / "exposure_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
