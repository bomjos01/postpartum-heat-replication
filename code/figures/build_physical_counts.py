"""Count selected claims-recorded physical diagnoses for the Figure 4 cohort."""

from pathlib import Path

import duckdb


PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "outputs"
FIGURE_DIR = OUT / "figures" / "figure_4_diagnoses"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
DATABASE = PROJECT / "outputs" / "cohort" / "postpartum.duckdb"
OUTPUT = FIGURE_DIR / "physical_counts.csv"


def main():
    with duckdb.connect(str(DATABASE), read_only=True) as con:
        con.execute("SET threads = 5; SET memory_limit = '4GB'")
        con.execute("""
            CREATE TEMP TABLE eligible AS
            SELECT delivery_id, hvid, admit, discharge, zip3,
                   CASE WHEN pay_type = 'COMMERCIAL' THEN 'commercial' ELSE 'medicaid' END AS payer,
                   year(discharge) AS year,
                   CASE WHEN age < 20 THEN '<20' WHEN age < 25 THEN '20-24'
                        WHEN age < 30 THEN '25-29' WHEN age < 35 THEN '30-34'
                        WHEN age < 40 THEN '35-39' ELSE '40+' END AS age_group
            FROM analysis_covariates
            WHERE month(discharge) BETWEEN 5 AND 8 AND year(discharge) BETWEEN 2021 AND 2024
              AND pay_type IN ('COMMERCIAL', 'MANAGED MEDICAID')
        """)
        cohort_totals = con.sql("SELECT payer, count(*) FROM eligible GROUP BY payer").fetchall()
        if dict(cohort_totals) != {"commercial": 385317, "medicaid": 847727}:
            raise ValueError(f"Cohort does not match the paper's 60-day cohort: {cohort_totals}")

        counts = con.sql("""
            WITH prefixes AS (
                SELECT prefix,
                       CASE WHEN condition IN ('chronic_hypertension', 'hypertensive_disorder_pregnancy')
                                 THEN 'hypertension'
                            WHEN condition IN ('pregestational_diabetes', 'gestational_diabetes')
                                 THEN 'diabetes'
                            ELSE condition END AS condition
                FROM condition_map
                WHERE condition IN ('chronic_hypertension', 'hypertensive_disorder_pregnancy',
                                    'pregestational_diabetes', 'gestational_diabetes',
                                    'obesity', 'anemia', 'asthma')
            ), diagnoses AS MATERIALIZED (
                -- The historical table name describes its original use. Source diagnosis dates span both windows.
                SELECT DISTINCT s.delivery_id,
                       CASE WHEN x.date_start <= s.discharge THEN 'delivery' ELSE 'postpartum' END AS period,
                       m.condition
                FROM eligible s JOIN predelivery_dx x USING (hvid)
                JOIN prefixes m ON starts_with(x.code, m.prefix)
                WHERE x.date_start BETWEEN s.admit AND s.discharge + 60
            ), cases AS (
                SELECT * FROM diagnoses
                UNION ALL
                SELECT DISTINCT delivery_id, period, 'any_physical' AS condition FROM diagnoses
            ), denominators AS (
                SELECT zip3, payer, year, age_group, count(*) AS n FROM eligible GROUP BY ALL
            ), numerators AS (
                SELECT period, condition, zip3, payer, year, age_group, count(*) AS events
                FROM cases JOIN eligible USING (delivery_id) GROUP BY ALL
            ), categories AS (
                SELECT DISTINCT condition FROM prefixes UNION ALL SELECT 'any_physical'
            ), periods AS (
                SELECT * FROM (VALUES ('delivery'), ('postpartum')) AS p(period)
            )
            SELECT period, condition, zip3, payer, year, age_group, n, coalesce(events, 0) AS events
            FROM periods CROSS JOIN categories CROSS JOIN denominators
            LEFT JOIN numerators USING (period, condition, zip3, payer, year, age_group)
            ORDER BY period, condition, payer, year, age_group, zip3
        """).df()

        if counts.duplicated(["period", "condition", "zip3", "payer", "year", "age_group"]).any():
            raise ValueError("Duplicate stratum rows")
        if not counts.events.between(0, counts.n).all():
            raise ValueError("A stratum's case count exceeds its denominator")
        totals = counts.groupby(["period", "condition", "payer"])[["n", "events"]].sum()
        if len(totals) != 24 or any(
            n != dict(cohort_totals)[payer] for (_, _, payer), n in totals.n.items()
        ):
            raise ValueError("Cohort denominators differ across conditions or periods")
        counts.to_csv(OUTPUT, index=False)
        print(totals.assign(percent=100 * totals.events / totals.n).round(4).to_string())
        print("Original study acute complication composite, postpartum days 1–60:")
        print(con.sql("""
            WITH acute AS (
                SELECT DISTINCT delivery_id FROM outcome_events
                WHERE outcome = 'complication' AND day BETWEEN 1 AND 60
            )
            SELECT payer, count(*) AS n, count(acute.delivery_id) AS events
            FROM eligible LEFT JOIN acute USING (delivery_id) GROUP BY payer ORDER BY payer
        """).df().to_string(index=False))
        print(f"Wrote {len(counts):,} stratum rows to {OUTPUT}")


if __name__ == "__main__":
    main()
