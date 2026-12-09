"""Delivery-level covariates for the Aim 1 cohort: delivery mode, plural birth, preterm birth,
pre-delivery health conditions and prior ED use.

Pre-delivery conditions are recorded from 12 months before the estimated pregnancy start (bounded by
the start of the data, January 2021) through delivery discharge, so conditions first coded during the
delivery stay (e.g., pre-eclampsia) count. Because the lookback depends on when data begin, analyses
of conditions should use the subset enrolled from pregnancy start (enrolled_pregnancy_d90).

Reads the raw diagnosis and visit CSVs once each (read-only) and claims.duckdb (birth codes).
Writes table analysis_covariates (primary cohort) to outputs/cohort/postpartum.duckdb and
outputs/covariate_summary.json.
"""
import json
import sys
import tempfile
import time
from pathlib import Path

import outcome_codebook as cb

PROJECT = Path(__file__).resolve().parents[2]
import duckdb  # noqa: E402

RAW = PROJECT / "data" / "claims"
DB = PROJECT / "outputs" / "cohort" / "postpartum.duckdb"
CLAIMS_DB = PROJECT / "outputs" / "cohort" / "claims.duckdb"
OUT = PROJECT / "outputs"
DATA_START = "2021-01-01"
PRIOR_ED_DAYS = 365


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def src(name):
    return (f"read_csv('{(RAW / f'{name}.csv').as_posix()}', delim='|', header=true, "
            f"all_varchar=true, strict_mode=true, parallel=true)")


def lits(codes):
    return ", ".join(f"'{c}'" for c in sorted(set(codes)))


def main():
    con = duckdb.connect(str(DB))
    con.execute("SET threads=16")
    con.execute("SET memory_limit='12GB'")
    con.execute("SET preserve_insertion_order=false")
    con.execute(f"SET temp_directory='{(Path(tempfile.gettempdir()) / 'duckdb_postpartum_spill').as_posix()}'")
    con.execute(f"ATTACH '{CLAIMS_DB.as_posix()}' AS c (READ_ONLY)")

    def build(name, sql):
        if con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [name]).fetchone()[0]:
            log(f"{name}: exists")
            return
        t0 = time.time()
        con.execute(f"CREATE TABLE {name} AS {sql}")
        log(f"{name}: {con.execute(f'SELECT count(*) FROM {name}').fetchone()[0]:,} rows ({time.time() - t0:.0f}s)")

    con.execute("CREATE OR REPLACE TABLE condition_map (condition VARCHAR, prefix VARCHAR)")
    con.executemany("INSERT INTO condition_map VALUES (?, ?)",
                    [(k, p) for k, ps in cb.PREDELIVERY_CONDITIONS.items() for p in ps])
    regex = "^(" + "|".join(sorted({p for ps in cb.PREDELIVERY_CONDITIONS.values() for p in ps})) + ")"

    build("predelivery_dx", f"""
        SELECT DISTINCT hvid, TRY_CAST(date_start AS DATE) AS date_start,
               upper(replace(diagnosis_code, '.', '')) AS code
        FROM {src('diagnosis')}
        WHERE diagnosis_qual = 'ICD-10'
          AND regexp_matches(upper(replace(diagnosis_code, '.', '')), '{regex}')
          AND hvid IN (SELECT hvid FROM cohort_hvid)""")
    build("prior_ed", f"""
        SELECT d.delivery_id, count(DISTINCT TRY_CAST(v.date_start AS DATE)) AS prior_ed_days
        FROM {src('visit')} v
        JOIN cohort d ON v.hvid = d.hvid
         AND TRY_CAST(v.date_start AS DATE) BETWEEN d.admit - {PRIOR_ED_DAYS} AND d.admit - 1
        WHERE v.location_of_care = 'HOSPITAL EMERGENCY ROOM'
        GROUP BY d.delivery_id""")
    build("delivery_conditions", f"""
        SELECT d.delivery_id, m.condition
        FROM delivery_covariates d
        JOIN predelivery_dx x ON x.hvid = d.hvid
         AND x.date_start BETWEEN greatest(DATE '{DATA_START}', d.pregnancy_start - 365) AND d.discharge
        JOIN condition_map m ON starts_with(x.code, m.prefix)
        GROUP BY ALL""")
    build("delivery_mode", f"""
        WITH codes AS (
            SELECT d.delivery_id, p.code FROM cohort d
            JOIN c.birth_px p ON p.hvid = d.hvid AND p.date_start BETWEEN d.admit - 2 AND d.discharge + 2
            UNION ALL
            SELECT d.delivery_id, x.code FROM cohort d
            JOIN c.birth_dx x ON x.hvid = d.hvid AND x.date_start BETWEEN d.admit - 2 AND d.discharge + 2)
        SELECT delivery_id,
               CASE WHEN bool_or(code IN ({lits(cb.CESAREAN_CODES)})) THEN 'cesarean'
                    WHEN bool_or(code IN ({lits(cb.VAGINAL_CODES)})) THEN 'vaginal' ELSE 'unknown' END AS delivery_mode,
               bool_or(regexp_matches(code, '^({"|".join(cb.PLURAL_BIRTH_PREFIXES)})')) AS plural_birth
        FROM codes GROUP BY delivery_id""")

    cond_cols = ",\n".join(
        f"coalesce(bool_or(dc.condition = '{k}'), FALSE) AS {k}" for k in cb.PREDELIVERY_CONDITIONS)
    con.execute("DROP TABLE IF EXISTS analysis_covariates")
    con.execute(f"""
        CREATE TABLE analysis_covariates AS
        SELECT d.delivery_id, d.hvid, d.zip3, d.state, d.admit, d.discharge, d.age, d.pay_type, d.race,
               d.ethnicity, d.ga_weeks, d.ga_recorded, d.ga_recorded AND d.ga_weeks < 37 AS preterm,
               d.discharge - d.admit AS length_of_stay, d.enrolled_pregnancy_d90, d.enrolled_grant_rule,
               coalesce(m.delivery_mode, 'unknown') AS delivery_mode, coalesce(m.plural_birth, FALSE) AS plural_birth,
               b.ob_billing, coalesce(e.prior_ed_days, 0) AS prior_ed_days,
               {cond_cols}
        FROM delivery_covariates d
        JOIN primary_cohort USING (delivery_id)
        LEFT JOIN delivery_mode m USING (delivery_id)
        LEFT JOIN delivery_billing b USING (delivery_id)
        LEFT JOIN prior_ed e USING (delivery_id)
        LEFT JOIN delivery_conditions dc USING (delivery_id)
        GROUP BY ALL""")
    log(f"analysis_covariates: {con.execute('SELECT count(*) FROM analysis_covariates').fetchone()[0]:,} rows")

    shares = lambda where="TRUE": dict(zip(
        ["deliveries", *cb.PREDELIVERY_CONDITIONS, "preterm", "plural_birth", "any_prior_ed"],
        con.execute(f"""SELECT count(*), {', '.join(f'avg({k}::INT)' for k in cb.PREDELIVERY_CONDITIONS)},
                               avg(preterm::INT), avg(plural_birth::INT), avg((prior_ed_days > 0)::INT)
                        FROM analysis_covariates WHERE {where}""").fetchone()))
    summary = dict(
        delivery_mode=dict(con.execute("""SELECT delivery_mode, count(*) / sum(count(*)) OVER ()
                                          FROM analysis_covariates GROUP BY 1""").fetchall()),
        age=dict(zip(["mean", "p5", "p95", "missing"], con.execute(
            "SELECT avg(age), quantile_cont(age, 0.05), quantile_cont(age, 0.95), avg((age IS NULL)::INT) FROM analysis_covariates").fetchone())),
        primary=shares(),
        enrolled_from_pregnancy=shares("enrolled_pregnancy_d90"),
    )
    (OUT / "covariate_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
