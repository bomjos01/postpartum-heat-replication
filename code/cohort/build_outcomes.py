"""Extract postpartum outcomes, enrollment and demographics for the Aim 1 cohort.

Raw HealthVerity CSVs (data/claims/) are scanned once each, read-only, keeping only rows for cohort
mothers that the analysis needs. Results go to outputs/cohort/postpartum.duckdb; summaries to
outputs/outcome_summary.json and outputs/outcome_rates.csv. Each table is built once; re-running
resumes from the first missing table (drop a table to rebuild it).

Cohort: deliveries in outputs/delivery_exposure.parquet (build_postpartum_exposure.py).
Window: days 1–90 after delivery discharge. Outcome definitions: scripts/outcome_codebook.py.

Enrollment: every delivery keeps flags for each continuous-enrollment rule, so the analytic cohort
can be chosen later without re-extracting:
  enrolled_delivery_d90      continuous MEDICAL enrollment from delivery admission through day 90
  enrolled_pregnancy_d90     ... from estimated pregnancy start (gestational age from Z3A codes)
  enrolled_grant_rule        ... from 12 months before pregnancy start (grant protocol)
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
CLAIMS_DB = PROJECT / "outputs" / "cohort" / "claims.duckdb"
DB = PROJECT / "outputs" / "cohort" / "postpartum.duckdb"
OUT = PROJECT / "outputs"
FOLLOWUP_DAYS = 90
ENROLL_GAP_DAYS = 1           # enrollment segments are whole months; adjacent months differ by 1 day
DEFAULT_GA_WEEKS = 39         # when no Z3A gestational-age code is recorded at delivery
# Primary cohort (decided October 2026): continuous medical enrollment from delivery admission through
# day 90, with commercial or Medicaid coverage (MULTIPLE = both); Medicare Advantage/unknown excluded.
PRIMARY_PAYERS = ("COMMERCIAL", "MANAGED MEDICAID", "MULTIPLE")


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def src(name):
    return (f"read_csv('{(RAW / f'{name}.csv').as_posix()}', delim='|', header=true, "
            f"all_varchar=true, strict_mode=true, parallel=true)")


def lits(codes):
    return ", ".join(f"'{c}'" for c in sorted(set(codes)))


def main():
    DB.parent.mkdir(exist_ok=True)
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
        n = con.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
        log(f"{name}: {n:,} rows ({time.time() - t0:.0f}s)")

    # Code map (prefix → outcome/group) used to label diagnosis hits
    con.execute("CREATE OR REPLACE TABLE code_map (outcome VARCHAR, grp VARCHAR, prefix VARCHAR, description VARCHAR)")
    con.executemany("INSERT INTO code_map VALUES (?, ?, ?, ?)", cb.diagnosis_prefixes())
    dx_regex = "^(" + "|".join(sorted({r[2] for r in cb.diagnosis_prefixes()} | {cb.GESTATIONAL_AGE_PREFIX})) + ")"
    rev_codes = cb.ED_REVENUE_CODES + [c.lstrip("0") for c in cb.ED_REVENUE_CODES]

    # ---- Cohort ---------------------------------------------------------------------------
    build("cohort", f"""
        SELECT e.delivery_id, e.hvid, e.admit, e.discharge, try_cast(e.year_of_birth AS INT) AS year_of_birth,
               x.zip3, x.state
        FROM c.eligible_deliveries e
        JOIN read_parquet('{(OUT / 'delivery_exposure.parquet').as_posix()}') x USING (delivery_id)""")
    build("cohort_hvid", "SELECT DISTINCT hvid FROM cohort")

    # ---- Raw scans (one pass each) ----------------------------------------------------------
    build("followup_visits", f"""
        SELECT d.delivery_id, v.visit_id, v.hvid, TRY_CAST(v.date_start AS DATE) AS date_start,
               TRY_CAST(v.date_start AS DATE) - d.discharge AS day, v.location_of_care, v.inpatient_ind
        FROM {src('visit')} v
        JOIN cohort d ON v.hvid = d.hvid
         AND TRY_CAST(v.date_start AS DATE) BETWEEN d.discharge + 1 AND d.discharge + {FOLLOWUP_DAYS}
        WHERE v.location_of_care <> 'PRESCRIPTION FILL'""")
    build("dx_hits", f"""
        SELECT DISTINCT visit_id, hvid, TRY_CAST(date_start AS DATE) AS date_start,
               upper(replace(diagnosis_code, '.', '')) AS code
        FROM {src('diagnosis')}
        WHERE diagnosis_qual = 'ICD-10'
          AND regexp_matches(upper(replace(diagnosis_code, '.', '')), '{dx_regex}')
          AND hvid IN (SELECT hvid FROM cohort_hvid)""")
    build("px_hits", f"""
        SELECT DISTINCT visit_id, hvid, TRY_CAST(date_start AS DATE) AS date_start,
               upper(procedure_code) AS code, procedure_qual, revenue_code
        FROM {src('procedure')}
        WHERE (upper(procedure_code) IN ({lits(cb.ROUTINE_PX)}) OR revenue_code IN ({lits(rev_codes)}))
          AND hvid IN (SELECT hvid FROM cohort_hvid)""")
    build("enrollment", f"""
        SELECT hvid, benefit_type, pay_type, line_of_business,
               TRY_CAST(date_start AS DATE) AS date_start, TRY_CAST(date_end AS DATE) AS date_end
        FROM {src('enrollment')} WHERE hvid IN (SELECT hvid FROM cohort_hvid)""")
    build("patient_demo", f"""
        SELECT hvid, race, ethnicity, TRY_CAST(date_start AS DATE) AS date_start, TRY_CAST(date_end AS DATE) AS date_end
        FROM {src('patient')} WHERE hvid IN (SELECT hvid FROM cohort_hvid)""")

    # ---- Gestational age, enrollment and demographics per delivery ---------------------------
    build("delivery_ga", """
        SELECT d.delivery_id, max(try_cast(substr(x.code, 4, 2) AS INT)) AS ga_weeks
        FROM cohort d JOIN dx_hits x ON x.hvid = d.hvid AND x.date_start BETWEEN d.admit AND d.discharge
        WHERE starts_with(x.code, 'Z3A') AND try_cast(substr(x.code, 4, 2) AS INT) BETWEEN 20 AND 42
        GROUP BY d.delivery_id""")
    build("medical_spans", f"""
        WITH s AS (SELECT hvid, date_start, date_end FROM enrollment WHERE benefit_type = 'MEDICAL'),
        o AS (SELECT *, max(date_end) OVER (PARTITION BY hvid ORDER BY date_start
                        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prev_end FROM s),
        g AS (SELECT *, sum(CASE WHEN prev_end IS NULL OR date_start > prev_end + {ENROLL_GAP_DAYS} THEN 1 ELSE 0 END)
                        OVER (PARTITION BY hvid ORDER BY date_start ROWS UNBOUNDED PRECEDING) AS island FROM o)
        SELECT hvid, island, min(date_start) AS span_start, max(date_end) AS span_end FROM g GROUP BY ALL""")
    build("delivery_covariates", f"""
        WITH base AS (
            SELECT d.*, coalesce(ga.ga_weeks, {DEFAULT_GA_WEEKS}) AS ga_weeks, ga.ga_weeks IS NOT NULL AS ga_recorded,
                   d.admit - CAST(7 * coalesce(ga.ga_weeks, {DEFAULT_GA_WEEKS}) AS INTEGER) AS pregnancy_start
            FROM cohort d LEFT JOIN delivery_ga ga USING (delivery_id)),
        span AS (
            SELECT b.delivery_id, min(s.span_start) AS span_start
            FROM base b JOIN medical_spans s
              ON s.hvid = b.hvid AND s.span_start <= b.admit AND s.span_end >= b.discharge + {FOLLOWUP_DAYS}
            GROUP BY b.delivery_id),
        payer AS (
            SELECT b.delivery_id,
                   CASE WHEN count(DISTINCT e.pay_type) = 1 THEN min(e.pay_type)
                        WHEN count(DISTINCT e.pay_type) > 1 THEN 'MULTIPLE' END AS pay_type
            FROM base b JOIN enrollment e
              ON e.hvid = b.hvid AND e.benefit_type = 'MEDICAL' AND b.discharge BETWEEN e.date_start AND e.date_end
            GROUP BY b.delivery_id),
        demo AS (
            SELECT b.delivery_id, arg_max(p.race, p.date_end) AS race, arg_max(p.ethnicity, p.date_end) AS ethnicity
            FROM base b JOIN patient_demo p ON p.hvid = b.hvid AND p.date_start <= b.discharge
            GROUP BY b.delivery_id)
        SELECT b.delivery_id, b.hvid, b.admit, b.discharge, b.zip3, b.state,
               year(b.discharge) - b.year_of_birth AS age, b.ga_weeks, b.ga_recorded, b.pregnancy_start,
               coalesce(py.pay_type, 'NOT ENROLLED AT DISCHARGE') AS pay_type, dm.race, dm.ethnicity,
               b.admit - sp.span_start AS enrolled_days_before_admit,
               sp.span_start IS NOT NULL AS enrolled_delivery_d90,
               coalesce(sp.span_start <= b.pregnancy_start, FALSE) AS enrolled_pregnancy_d90,
               coalesce(sp.span_start <= b.pregnancy_start - 365, FALSE) AS enrolled_grant_rule
        FROM base b LEFT JOIN span sp USING (delivery_id) LEFT JOIN payer py USING (delivery_id)
        LEFT JOIN demo dm USING (delivery_id)""")

    build("primary_cohort", f"""
        SELECT delivery_id FROM delivery_covariates
        WHERE enrolled_delivery_d90 AND pay_type IN {PRIMARY_PAYERS}""")
    con.execute(f"COPY primary_cohort TO '{(OUT / 'primary_cohort_ids.parquet').as_posix()}' (FORMAT parquet)")
    build("delivery_billing", f"""
        WITH ob AS (
            SELECT d.delivery_id,
                   bool_or(p.code IN ({lits(cb.OB_POSTPARTUM_BUNDLED)})) AS bundled,
                   bool_or(p.code IN ({lits(cb.OB_DELIVERY_ONLY)})) AS delivery_only
            FROM cohort d JOIN c.birth_px p
              ON p.hvid = d.hvid AND p.date_start BETWEEN d.admit - 30 AND d.discharge + 120
            GROUP BY d.delivery_id)
        SELECT d.delivery_id,
               CASE WHEN ob.bundled THEN 'postpartum_bundled'
                    WHEN ob.delivery_only THEN 'delivery_only' ELSE 'no_ob_cpt' END AS ob_billing
        FROM cohort d LEFT JOIN ob USING (delivery_id)""")

    # ---- Outcome events (one row per delivery × follow-up day × outcome) ----------------------
    # ED visits: HealthVerity splits an ED encounter into the professional claim (site of care
    # HOSPITAL EMERGENCY ROOM) and the facility claim (outpatient HOSPITAL, or inpatient if admitted,
    # carrying ED revenue codes 045x/0981). An ED visit is either.
    build("ed_visits", f"""
        SELECT DISTINCT v.visit_id, v.delivery_id, v.day,
               v.location_of_care = '{cb.ED_LOCATION}' AS professional_ed,
               v.visit_id IN (SELECT visit_id FROM px_hits WHERE revenue_code IN ({lits(rev_codes)})) AS facility_ed
        FROM followup_visits v
        WHERE v.location_of_care = '{cb.ED_LOCATION}'
           OR v.visit_id IN (SELECT visit_id FROM px_hits WHERE revenue_code IN ({lits(rev_codes)}))""")
    is_ed = "v.visit_id IN (SELECT visit_id FROM ed_visits)"
    is_ip = f"v.location_of_care = '{cb.INPATIENT[0]}' AND v.inpatient_ind = '{cb.INPATIENT[1]}'"
    build("acute_dx_events", f"""
        SELECT DISTINCT v.delivery_id, v.day, CASE WHEN {is_ip} THEN 'IP' ELSE 'ED' END AS setting,
               m.outcome, m.grp
        FROM followup_visits v
        JOIN dx_hits x ON x.visit_id = v.visit_id
        JOIN code_map m ON starts_with(x.code, m.prefix) AND m.outcome IN ('complication', 'heat_related')
        WHERE ({is_ed}) OR ({is_ip})""")
    build("outcome_events", f"""
        WITH ed AS (SELECT DISTINCT delivery_id, day FROM ed_visits),
        acute AS (
            -- An admission that starts the day after a qualifying ED visit for the same outcome is the
            -- same episode; same-day ED and admission collapse because events are counted per day.
            SELECT a.delivery_id, a.day, a.outcome, a.grp FROM acute_dx_events a
            WHERE NOT (a.setting = 'IP' AND EXISTS (
                SELECT 1 FROM acute_dx_events p WHERE p.delivery_id = a.delivery_id AND p.outcome = a.outcome
                  AND p.setting = 'ED' AND p.day = a.day - 1))),
        routine AS (
            SELECT DISTINCT v.delivery_id, v.day FROM followup_visits v
            WHERE NOT ({is_ed}) AND NOT ({is_ip})
              AND (EXISTS (SELECT 1 FROM dx_hits x JOIN code_map m ON starts_with(x.code, m.prefix)
                           WHERE x.visit_id = v.visit_id AND m.outcome = 'routine_care')
                   OR EXISTS (SELECT 1 FROM px_hits p WHERE p.visit_id = v.visit_id
                              AND p.code IN ({lits(cb.ROUTINE_PX)})))),
        outpatient AS (SELECT DISTINCT delivery_id, day FROM followup_visits
                       WHERE location_of_care IN ({lits(cb.OUTPATIENT_CONTACT)}))
        SELECT delivery_id, day, 'ed_visit' AS outcome, NULL AS grp FROM ed
        UNION ALL SELECT DISTINCT delivery_id, day, outcome, NULL FROM acute
        UNION ALL SELECT DISTINCT delivery_id, day, outcome || ':' || grp, grp FROM acute
        UNION ALL SELECT delivery_id, day, 'routine_care', NULL FROM routine
        UNION ALL SELECT delivery_id, day, 'any_outpatient', NULL FROM outpatient""")

    # ---- Summaries --------------------------------------------------------------------------
    q = lambda sql: con.execute(sql).fetchone()
    in_primary = "c.delivery_id IN (SELECT delivery_id FROM primary_cohort)"
    billing = lambda kind: f"c.delivery_id IN (SELECT delivery_id FROM delivery_billing WHERE ob_billing = '{kind}')"
    cohorts = {
        "primary": in_primary,
        "primary_postpartum_bundled": f"{in_primary} AND {billing('postpartum_bundled')}",
        "primary_delivery_only": f"{in_primary} AND {billing('delivery_only')}",
        "all": "TRUE",
        "enrolled_delivery_d90": "c.enrolled_delivery_d90",
        "enrolled_pregnancy_d90": "c.enrolled_pregnancy_d90",
        "enrolled_grant_rule": "c.enrolled_grant_rule",
    }
    rates = con.execute(f"""
        WITH c AS (SELECT * FROM delivery_covariates)
        {' UNION ALL '.join(f'''
        SELECT '{name}' AS cohort, e.outcome, count(DISTINCT c.delivery_id) AS deliveries,
               count(e.day) AS encounter_days,
               count(DISTINCT e.delivery_id) AS deliveries_with_event
        FROM c LEFT JOIN outcome_events e ON e.delivery_id = c.delivery_id WHERE {cond}
        GROUP BY e.outcome''' for name, cond in cohorts.items())}""").df()
    sizes = {name: q(f"SELECT count(*) FROM delivery_covariates c WHERE {cond}")[0] for name, cond in cohorts.items()}
    rates = rates[rates.outcome.notna()].copy()
    rates["deliveries"] = rates.cohort.map(sizes)
    rates["person_days"] = rates.deliveries * FOLLOWUP_DAYS
    rates["per_10000_person_days"] = rates.encounter_days / rates.person_days * 1e4
    rates["share_deliveries_with_event"] = rates.deliveries_with_event / rates.deliveries
    rates.sort_values(["cohort", "outcome"]).to_csv(OUT / "outcome_rates.csv", index=False)

    summary = dict(
        cohort_sizes=sizes,
        ga_recorded_share=q("SELECT avg(ga_recorded::INT) FROM delivery_covariates")[0],
        pay_type=dict(con.execute(f"""SELECT pay_type, count(*) / sum(count(*)) OVER ()
                                      FROM delivery_covariates c WHERE {in_primary} GROUP BY 1""").fetchall()),
        race=dict(con.execute(f"""SELECT coalesce(race, 'MISSING'), count(*) / sum(count(*)) OVER ()
                                  FROM delivery_covariates c WHERE {in_primary} GROUP BY 1""").fetchall()),
        ob_billing=dict(con.execute(f"""SELECT ob_billing, count(*) / sum(count(*)) OVER ()
                                        FROM delivery_billing c WHERE {in_primary} GROUP BY 1""").fetchall()),
        # Descriptive only: dated routine visit in days 1–90, or postpartum care bundled into the delivery fee
        postpartum_care_dated_or_billed=q(f"""
            SELECT avg((b.ob_billing = 'postpartum_bundled'
                        OR c.delivery_id IN (SELECT delivery_id FROM outcome_events WHERE outcome = 'routine_care'))::INT)
            FROM delivery_billing c JOIN delivery_billing b USING (delivery_id) WHERE {in_primary}""")[0],
        ed_days_by_source=dict(con.execute("""
            WITH d AS (SELECT delivery_id, day, bool_or(professional_ed) AS prof, bool_or(facility_ed) AS fac
                       FROM ed_visits GROUP BY ALL)
            SELECT CASE WHEN prof AND fac THEN 'both' WHEN prof THEN 'professional_only' ELSE 'facility_only' END,
                   count(*) FROM d GROUP BY 1""").fetchall()),
    )
    (OUT / "outcome_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    log("Summary written")
    print(json.dumps(summary, indent=2, default=float))
    print(rates[rates.cohort.isin(["all", "enrolled_delivery_d90"])]
          [["cohort", "outcome", "per_10000_person_days", "share_deliveries_with_event"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
