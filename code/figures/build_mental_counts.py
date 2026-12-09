"""Aggregate recorded mental and behavioral diagnoses in the postpartum study cohort."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import duckdb


PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "outputs"
FIGURE_DIR = OUT / "figures" / "figure_4_diagnoses"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
DIAGNOSES = PROJECT / "data" / "claims" / "diagnosis.csv"
DB = PROJECT / "outputs" / "cohort" / "postpartum.duckdb"


def quote(path):
    return "'" + path.as_posix().replace("'", "''") + "'"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-only", action="store_true", help="Skip supplemental F40 and F53.0 codes.")
    args = parser.parse_args()
    started = perf_counter()

    with TemporaryDirectory(prefix="postpartum_mental_counts_") as spill, duckdb.connect(str(DB), read_only=True) as con:
        con.execute("SET threads = 8; SET memory_limit = '5GB'; SET preserve_insertion_order = false")
        con.execute(f"SET temp_directory = {quote(Path(spill))}")
        con.execute("""
            CREATE TEMP TABLE target AS
            SELECT delivery_id, hvid, admit, discharge, lpad(zip3, 3, '0') AS zip3,
                   CASE pay_type WHEN 'COMMERCIAL' THEN 'commercial' ELSE 'medicaid' END AS payer,
                   year(discharge)::INTEGER AS year,
                   CASE WHEN age < 20 THEN '<20' WHEN age < 25 THEN '20-24' WHEN age < 30 THEN '25-29'
                        WHEN age < 35 THEN '30-34' WHEN age < 40 THEN '35-39' ELSE '40+' END AS age_group
            FROM analysis_covariates
            WHERE month(discharge) BETWEEN 5 AND 8 AND year(discharge) BETWEEN 2021 AND 2024
              AND pay_type IN ('COMMERCIAL', 'MANAGED MEDICAID');
        """)
        population = dict(con.execute("SELECT payer, count(*) FROM target GROUP BY payer").fetchall())
        if population != {"commercial": 385317, "medicaid": 847727}:
            raise ValueError(f"Unexpected cohort counts: {population}")

        con.execute("""
            CREATE TEMP TABLE supplemental (hvid VARCHAR, date_start DATE, condition VARCHAR);
        """)
        if not args.cache_only:
            print("Scanning raw claims for supplemental F40 and F53.0 diagnoses", flush=True)
            con.execute(f"""
                INSERT INTO supplemental
                SELECT DISTINCT hvid, try_cast(date_start AS DATE) AS date_start,
                       CASE WHEN starts_with(upper(diagnosis_code), 'F40') THEN 'anxiety' ELSE 'depression' END
                FROM read_csv({quote(DIAGNOSES)}, delim='|', header=true, all_varchar=true,
                              strict_mode=true, parallel=true)
                WHERE diagnosis_qual = 'ICD-10'
                  AND (starts_with(upper(diagnosis_code), 'F40')
                       OR upper(replace(diagnosis_code, '.', '')) = 'F530')
                  AND try_cast(date_start AS DATE) BETWEEN DATE '2021-01-01' AND DATE '2024-10-30'
                  AND hvid IN (SELECT hvid FROM target);
            """)
            counts = con.execute("SELECT condition, count(*) FROM supplemental GROUP BY condition").fetchall()
            if {name for name, count in counts if count > 0} != {"anxiety", "depression"}:
                raise ValueError(f"Supplemental code scan did not return both diagnoses: {counts}")
            print(f"Supplemental scan complete after {perf_counter() - started:.0f}s", flush=True)

        final = FIGURE_DIR / ("mental_counts_cache_only.csv" if args.cache_only else "mental_counts.csv")
        pending = final.with_suffix(".pending.csv")
        try:
            con.execute(f"""
                COPY (
                    WITH diagnoses AS (
                        SELECT hvid, date_start,
                               CASE WHEN starts_with(code, 'F32') OR starts_with(code, 'F33') THEN 'depression'
                                    WHEN starts_with(code, 'F41') THEN 'anxiety'
                                    ELSE 'substance_related' END AS condition
                        FROM predelivery_dx
                        WHERE regexp_matches(code, '^F(32|33|41|1[0-689])')
                        UNION ALL
                        SELECT hvid, date_start, condition FROM supplemental
                    ), delivery_hits AS (
                        SELECT DISTINCT t.delivery_id, t.zip3, t.payer, t.year, t.age_group, d.condition,
                               CASE WHEN d.date_start <= t.discharge THEN 'delivery' ELSE 'postpartum' END AS period
                        FROM target t JOIN diagnoses d
                          ON d.hvid = t.hvid AND d.date_start BETWEEN t.admit AND t.discharge + 60
                    ), all_hits AS (
                        SELECT * FROM delivery_hits
                        UNION ALL
                        SELECT DISTINCT delivery_id, zip3, payer, year, age_group, 'any_mental', period
                        FROM delivery_hits
                    ), events AS (
                        SELECT period, condition, zip3, payer, year, age_group, count(*) AS events
                        FROM all_hits GROUP BY ALL
                    ), denominators AS (
                        SELECT zip3, payer, year, age_group, count(*) AS n FROM target GROUP BY ALL
                    )
                    SELECT period, condition, zip3, payer, year, age_group, n, coalesce(events, 0) AS events
                    FROM denominators
                    CROSS JOIN (VALUES ('delivery'), ('postpartum')) periods(period)
                    CROSS JOIN (VALUES ('depression'), ('anxiety'), ('substance_related'), ('any_mental')) conditions(condition)
                    LEFT JOIN events USING (period, condition, zip3, payer, year, age_group)
                    ORDER BY period, condition, zip3, payer, year, age_group
                ) TO {quote(pending)} (FORMAT CSV, HEADER TRUE);
            """)
            totals = con.execute(f"""
                SELECT period, condition, payer, sum(n)::BIGINT, sum(events)::BIGINT,
                       bool_and(events BETWEEN 0 AND n) AS valid
                FROM read_csv({quote(pending)}, types={{'zip3': 'VARCHAR'}}) GROUP BY ALL ORDER BY 1,2,3
            """).fetchall()
            if len(totals) != 16 or any(n != population[payer] or not valid for _, _, payer, n, _, valid in totals):
                raise ValueError(f"Invalid output counts: {totals}")
            pending.replace(final)
        finally:
            pending.unlink(missing_ok=True)
        print(f"Wrote {final.name} after {perf_counter() - started:.0f}s", flush=True)
        for summary in totals:
            print(summary)


if __name__ == "__main__":
    main()
