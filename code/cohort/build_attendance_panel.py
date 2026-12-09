"""General medical attendance by payer: ZIP3 × date × payer panel for all women in the sample, on any day they are
enrolled (pregnant, postpartum or neither), May–September 2021–2024.

Population  every mother in the delivery sample (a.cohort_hvid), on each day she has medical coverage of a single type
            (COMMERCIAL or MANAGED MEDICAID; days with both, or other payers, are dropped) and a residential ZIP3.
Visits      raw VISIT table (data/claims/visit.csv), medical (MX) and pharmacy (RX) provenance, by date_start. A woman counts
            once per day per category (any visit of that category that day).
  in_person     any in-person medical visit (all categories below except telehealth and prescription fills)
  office        OFFICE/CLINIC, FQHC, URGENT CARE, MENTAL HEALTH CENTER, SUBSTANCE ABUSE (routine ambulatory care)
  hosp_outpt    HOSPITAL (not inpatient), AMBULATORY SURGICAL CENTER
  lab           INDEPENDENT LAB
  ed            HOSPITAL EMERGENCY ROOM
  inpatient     HOSPITAL inpatient admission
  telehealth    TELEHEALTH
  rx_fill       PRESCRIPTION FILL (pharmacy claims)
Cells       zip3, date, payer: enrolled women (denominator) and women with ≥1 visit, per category.

Stages are cached in outputs/attendance/. Writes outputs/attendance/panel.parquet.
"""
import sys
import tempfile
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
import duckdb  # noqa: E402

CLAIMS_DB = PROJECT / "outputs" / "cohort" / "claims.duckdb"
POSTPARTUM_DB = PROJECT / "outputs" / "cohort" / "postpartum.duckdb"
VISIT = PROJECT / "data" / "claims" / "visit.csv"
CACHE = PROJECT / "outputs" / "attendance"
START, END = "2021-01-01", "2024-12-31"
MONTHS = (5, 6, 7, 8, 9)
CATEGORIES = {
    "office": "('OFFICE/CLINIC', 'FQHC', 'URGENT CARE', 'MENTAL HEALTH CENTER', 'SUBSTANCE ABUSE')",
    "hosp_outpt": "('AMBULATORY SURGICAL CENTER')",
    "lab": "('INDEPENDENT LAB')",
    "ed": "('HOSPITAL EMERGENCY ROOM')",
    "telehealth": "('TELEHEALTH')",
    "rx_fill": "('PRESCRIPTION FILL')",
}


def log(msg, t0):
    print(f"{time.strftime('%H:%M:%S')} {msg} ({time.time() - t0:.0f}s)", flush=True)


def main():
    t0 = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET threads=16")
    con.execute("SET memory_limit='20GB'")
    con.execute("SET preserve_insertion_order=false")
    con.execute(f"SET temp_directory='{(Path(tempfile.gettempdir()) / 'duckdb_postpartum_spill').as_posix()}'")
    con.execute(f"ATTACH '{CLAIMS_DB.as_posix()}' AS c (READ_ONLY)")
    con.execute(f"ATTACH '{POSTPARTUM_DB.as_posix()}' AS a (READ_ONLY)")

    # ---- person intervals with one payer type and one ZIP3 --------------------------------------------------
    intervals = CACHE / "intervals.parquet"
    if not intervals.exists():
        con.execute(f"""
            COPY (
                WITH e AS (
                    SELECT hvid, pay_type, greatest(date_start, DATE '{START}') AS s, least(date_end, DATE '{END}') AS t
                    FROM a.enrollment
                    WHERE benefit_type = 'MEDICAL' AND date_end >= DATE '{START}' AND date_start <= DATE '{END}'
                      AND hvid IN (SELECT hvid FROM a.cohort_hvid)),
                b AS (SELECT hvid, s AS d FROM e UNION SELECT hvid, t + 1 FROM e),
                el AS (SELECT hvid, d AS s, lead(d) OVER (PARTITION BY hvid ORDER BY d) - 1 AS t FROM b),
                pay AS (
                    SELECT el.hvid, el.s, el.t, min(e.pay_type) AS pay_type, count(DISTINCT e.pay_type) AS n_types
                    FROM el JOIN e ON e.hvid = el.hvid AND e.s <= el.s AND e.t >= el.t
                    WHERE el.t IS NOT NULL GROUP BY ALL)
                SELECT p.hvid, g.zip3,
                       CASE p.pay_type WHEN 'COMMERCIAL' THEN 'commercial' ELSE 'medicaid' END AS payer,
                       greatest(p.s, g.date_start) AS s, least(p.t, g.date_end) AS t
                FROM pay p JOIN c.patient_geo g
                  ON g.hvid = p.hvid AND g.date_start <= p.t AND g.date_end >= p.s
                WHERE p.n_types = 1 AND p.pay_type IN ('COMMERCIAL', 'MANAGED MEDICAID') AND g.zip3 IS NOT NULL
            ) TO '{intervals.as_posix()}' (FORMAT parquet)""")
    log(f"intervals: {con.execute(f'SELECT count(*), count(DISTINCT hvid) FROM {chr(39)}{intervals.as_posix()}{chr(39)}').fetchone()}", t0)

    # ---- denominators: enrolled women per zip3 × payer × date (delta + running sum) --------------------------
    denom = CACHE / "denominators.parquet"
    if not denom.exists():
        con.execute(f"""
            COPY (
                WITH delta AS (
                    SELECT zip3, payer, d, sum(x) AS x FROM (
                        SELECT zip3, payer, s AS d, 1 AS x FROM '{intervals.as_posix()}'
                        UNION ALL SELECT zip3, payer, t + 1, -1 FROM '{intervals.as_posix()}') GROUP BY ALL),
                cal AS (SELECT CAST(r.range AS DATE) AS d FROM range(DATE '{START}', DATE '{END}' + 1, INTERVAL 1 DAY) r),
                grid AS (SELECT z.zip3, z.payer, cal.d FROM (SELECT DISTINCT zip3, payer FROM delta) z, cal),
                running AS (
                    SELECT g.zip3, g.payer, g.d AS date,
                           sum(coalesce(delta.x, 0)) OVER (PARTITION BY g.zip3, g.payer ORDER BY g.d) AS enrolled
                    FROM grid g LEFT JOIN delta USING (zip3, payer, d))
                SELECT * FROM running WHERE month(date) IN {MONTHS} AND enrolled > 0
            ) TO '{denom.as_posix()}' (FORMAT parquet)""")
    log(f"denominators: {con.execute(f'SELECT count(*), sum(enrolled) FROM {chr(39)}{denom.as_posix()}{chr(39)}').fetchone()}", t0)

    # ---- visit days by category (one scan of visit.csv) -----------------------------------------------------
    vdays = CACHE / "visit_days.parquet"
    if not vdays.exists():
        cat = "CASE " + " ".join(f"WHEN location_of_care IN {v} THEN '{k}'" for k, v in CATEGORIES.items()) + \
              " WHEN location_of_care = 'HOSPITAL' AND inpatient_ind = 'Y' THEN 'inpatient'" + \
              " WHEN location_of_care = 'HOSPITAL' THEN 'hosp_outpt'" + \
              " WHEN provenance = 'MX' THEN 'other' END"
        con.execute(f"""
            COPY (
                SELECT DISTINCT hvid, try_cast(date_start AS DATE) AS date, {cat} AS category
                FROM read_csv('{VISIT.as_posix()}', delim='|', header=true, all_varchar=true, strict_mode=false,
                              parallel=true)
                WHERE month(try_cast(date_start AS DATE)) IN {MONTHS}
                  AND try_cast(date_start AS DATE) BETWEEN DATE '{START}' AND DATE '{END}'
                  AND hvid IN (SELECT hvid FROM a.cohort_hvid)
            ) TO '{vdays.as_posix()}' (FORMAT parquet)""")
    log(f"visit days: {con.execute(f'SELECT category, count(*) FROM {chr(39)}{vdays.as_posix()}{chr(39)} GROUP BY 1 ORDER BY 2 DESC').fetchall()}", t0)

    # ---- numerators and panel -------------------------------------------------------------------------------
    panel = CACHE / "panel.parquet"
    in_person = "('office', 'hosp_outpt', 'lab', 'ed', 'inpatient', 'other')"
    cats = list(CATEGORIES) + ["inpatient"]
    con.execute(f"""
        COPY (
            WITH v AS (
                SELECT i.zip3, i.payer, v.date, v.hvid, v.category
                FROM '{vdays.as_posix()}' v JOIN '{intervals.as_posix()}' i
                  ON i.hvid = v.hvid AND v.date BETWEEN i.s AND i.t),
            n AS (
                SELECT zip3, payer, date,
                       count(DISTINCT hvid) FILTER (category IN {in_person}) AS in_person,
                       {', '.join(f"count(DISTINCT hvid) FILTER (category = '{k}') AS {k}" for k in cats)}
                FROM v GROUP BY ALL)
            SELECT d.zip3, d.payer, d.date, d.enrolled,
                   {', '.join(f'coalesce(n.{k}, 0) AS {k}' for k in ['in_person'] + cats)}
            FROM '{denom.as_posix()}' d LEFT JOIN n USING (zip3, payer, date)
        ) TO '{panel.as_posix()}' (FORMAT parquet)""")
    print(con.execute(f"""SELECT payer, count(*) AS cells, avg(enrolled) AS mean_enrolled,
                                 1000 * sum(in_person) / sum(enrolled) AS in_person_per_1000,
                                 1000 * sum(office) / sum(enrolled) AS office_per_1000,
                                 1000 * sum(ed) / sum(enrolled) AS ed_per_1000
                          FROM '{panel.as_posix()}' GROUP BY 1""").df().to_string(), flush=True)
    log("panel written", t0)


if __name__ == "__main__":
    main()
