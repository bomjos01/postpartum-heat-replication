"""Construct delivery hospitalizations and observed postpartum ED use."""
import sys,json,time,csv
from pathlib import Path
COHORT = Path(__file__).resolve().parents[2] / 'outputs' / 'cohort'
import duckdb
con=duckdb.connect(str(COHORT/'claims.duckdb'))
con.execute("SET memory_limit='4GB'")
con.execute("SET threads=4")
con.execute("SET preserve_insertion_order=false")
con.execute(f"SET temp_directory='{(COHORT/'spill').as_posix()}'")
def run(name,sql):
    print(time.strftime('%H:%M:%S'),name,flush=True)
    con.execute('CREATE OR REPLACE TABLE '+name+' AS '+sql)
    print(con.execute('SELECT count(*) FROM '+name).fetchone()[0],'rows',flush=True)
run('birth_signals', 'SELECT * FROM birth_dx UNION SELECT * FROM birth_px')
run('ip_intervals', """
 WITH valid AS (
 SELECT DISTINCT hvid,visit_id,date_start,date_end FROM hospital_visits
 WHERE location_of_care='HOSPITAL' AND inpatient_ind='Y' AND date_end>=date_start
 AND hvid IN (SELECT hvid FROM birth_signals)
 ), previous AS (
 SELECT *,max(date_end) OVER(PARTITION BY hvid ORDER BY date_start,date_end,visit_id ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prior_end FROM valid
 ), numbered AS (
 SELECT *,sum(CASE WHEN prior_end IS NULL OR date_start>prior_end+1 THEN 1 ELSE 0 END)
 OVER(PARTITION BY hvid ORDER BY date_start,date_end,visit_id ROWS UNBOUNDED PRECEDING) AS episode FROM previous
 ) SELECT hvid,episode,min(date_start) AS admit,max(date_end) AS discharge,count(*) AS hospital_records FROM numbered GROUP BY hvid,episode
""")
run('delivery_candidates', """
 SELECT i.hvid,i.episode,i.admit,i.discharge,i.hospital_records,
 min(b.date_start) AS first_delivery_signal,
 bool_or(starts_with(b.code,'Z37') OR b.code IN ('O80','O82','O7582')) AS diagnosis_evidence,
 bool_or(starts_with(b.code,'10') OR starts_with(b.code,'59')) AS procedure_evidence
 FROM ip_intervals i JOIN birth_signals b ON i.hvid=b.hvid AND b.date_start BETWEEN i.admit AND i.discharge
 GROUP BY ALL
""")
run('delivery_geo', """
 SELECT d.*,count(DISTINCT nullif(trim(p.state),'')) AS n_states,
 min(nullif(trim(p.state),'')) AS state,
 min(p.year_of_birth) AS year_of_birth,min(p.gender) AS gender
 FROM delivery_candidates d LEFT JOIN patient_geo p ON d.hvid=p.hvid AND d.discharge BETWEEN p.date_start AND p.date_end
 GROUP BY ALL
""")
run('delivery_classified', """
 SELECT d.*,EXISTS(SELECT 1 FROM pregnancy_exclusions e WHERE e.hvid=d.hvid
 AND e.date_start BETWEEN d.admit AND d.discharge) AS non_delivery_pregnancy
 FROM delivery_geo d
""")
run('delivery_followup', """
 SELECT *,discharge+90 AS followup_end,
 lag(discharge) OVER(PARTITION BY hvid ORDER BY admit,discharge) AS previous_discharge
 FROM delivery_classified
""")
run('delivery_quality', """
 SELECT * FROM delivery_followup
 WHERE NOT non_delivery_pregnancy
 AND year(discharge)-try_cast(year_of_birth AS INT) BETWEEN 10 AND 60
 AND discharge-admit BETWEEN 0 AND 90
""")
# Greedy, anchored 180-day episode grouping prevents repeat delivery billing
# during follow-up from becoming an additional pregnancy. Later pregnancies
# remain eligible. This is NOT a restriction to the first birth per mother.
cur=con.execute('SELECT hvid,episode,first_delivery_signal FROM delivery_quality ORDER BY hvid,first_delivery_signal,admit,discharge')
last_person=None;anchor=None;kept=0;removed=0
with (COHORT/'kept_delivery_keys.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['hvid','episode'])
    while batch:=cur.fetchmany(50000):
        for person,episode,date in batch:
            if person!=last_person or (date-anchor).days>=180:
                w.writerow([person,episode]);last_person=person;anchor=date;kept+=1
            else:removed+=1
print('180-day delivery grouping:',kept,'retained;',removed,'repeat-coded hospitalizations removed',flush=True)
run('distinct_deliveries', f"""
 SELECT d.* FROM delivery_quality d JOIN read_csv('{(COHORT/'kept_delivery_keys.csv').as_posix()}',header=true,types={{'hvid':'VARCHAR','episode':'BIGINT'}}) k USING(hvid,episode)
""")
run('eligible_deliveries', """
 SELECT row_number() OVER(ORDER BY hvid,admit,discharge) AS delivery_id,*
 FROM distinct_deliveries
 WHERE admit>=DATE '2021-01-01' AND discharge+90<=DATE '2024-12-31'
 AND NOT non_delivery_pregnancy
 AND n_states=1 AND state IN ('AL','AK','AZ','AR','CA','CO','CT','DE','DC','FL','GA','HI','ID','IL','IN','IA','KS','KY','LA','ME','MD','MA','MI','MN','MS','MO','MT','NE','NV','NH','NJ','NM','NY','NC','ND','OH','OK','OR','PA','RI','SC','SD','TN','TX','UT','VT','VA','WA','WV','WI','WY')
""")
run('delivery_outcomes', """
 SELECT d.*,EXISTS(SELECT 1 FROM hospital_visits e WHERE e.hvid=d.hvid AND e.location_of_care='HOSPITAL EMERGENCY ROOM'
 AND e.date_start>d.discharge AND e.date_start<=d.followup_end) AS any_ed
 FROM eligible_deliveries d
""")
queries={
 'source_counts':"SELECT 'diagnosis signals' AS source,count(*) AS n FROM birth_dx UNION ALL SELECT 'procedure signals',count(*) FROM birth_px UNION ALL SELECT 'hospital and ED visits',count(*) FROM hospital_visits",
 'candidate_flow':"SELECT count(*) AS candidates,count(*) FILTER(WHERE discharge+90>DATE '2024-12-31') AS calendar_censored,count(*) FILTER(WHERE n_states=0) AS missing_state,count(*) FILTER(WHERE n_states>1) AS conflicting_states,count(*) FILTER(WHERE non_delivery_pregnancy) AS non_delivery_pregnancy,count(*) FILTER(WHERE state NOT IN ('AL','AK','AZ','AR','CA','CO','CT','DE','DC','FL','GA','HI','ID','IL','IN','IA','KS','KY','LA','ME','MD','MA','MI','MN','MS','MO','MT','NE','NV','NH','NJ','NM','NY','NC','ND','OH','OK','OR','PA','RI','SC','SD','TN','TX','UT','VT','VA','WA','WV','WI','WY')) AS nonstate FROM delivery_classified",
 'close_deliveries':"SELECT count(*) FILTER(WHERE admit-previous_discharge<42) AS within42,count(*) FILTER(WHERE admit-previous_discharge<180) AS within180 FROM delivery_followup",
 'evidence':"SELECT diagnosis_evidence,procedure_evidence,count(*) AS n FROM delivery_candidates GROUP BY ALL",
 'by_year':"SELECT year(discharge) AS year,count(*) AS deliveries,count(DISTINCT hvid) AS people,avg(any_ed::INT)*100 AS ed_pct FROM delivery_outcomes GROUP BY ALL ORDER BY year",
 'totals':"SELECT count(*) AS deliveries,count(DISTINCT hvid) AS people,sum(any_ed::INT) AS ed_n,min(discharge) AS first_discharge,max(discharge) AS last_discharge FROM delivery_outcomes",
 'dates':"SELECT min(date_start) AS visit_start_min,max(date_start) AS visit_start_max,max(date_end) AS visit_end_max FROM hospital_visits",
 'los':"SELECT min(discharge-admit) AS min_los,quantile_cont(discharge-admit,[.5,.9,.99,.999]) AS los_quantiles,max(discharge-admit) AS max_los FROM delivery_candidates",
 'gender':"SELECT gender,count(*) AS n FROM eligible_deliveries GROUP BY ALL",
 'quality_flow':"SELECT (SELECT count(*) FROM delivery_followup) AS candidates,(SELECT count(*) FROM delivery_quality) AS after_pregnancy_age_los_screen,(SELECT count(*) FROM distinct_deliveries) AS after_180day_grouping,(SELECT count(*) FROM eligible_deliveries) AS final_eligible",
 'quality_exclusions':"SELECT count(*) FILTER(WHERE discharge-admit>90) AS hospital_stay_over90,count(*) FILTER(WHERE year(discharge)-try_cast(year_of_birth AS INT) NOT BETWEEN 10 AND 60 OR year_of_birth IS NULL) AS age_missing_or_outside10to60 FROM delivery_followup",
 'close_eligible':"WITH x AS(SELECT *,lag(discharge) OVER(PARTITION BY hvid ORDER BY admit,discharge) AS prev FROM eligible_deliveries) SELECT count(*) FILTER(WHERE admit-prev<42) AS within42,count(*) FILTER(WHERE admit-prev<180) AS within180 FROM x",
 'age':"SELECT min(year(discharge)-try_cast(year_of_birth AS INT)) AS min_age,max(year(discharge)-try_cast(year_of_birth AS INT)) AS max_age,count(*) FILTER(WHERE year(discharge)-try_cast(year_of_birth AS INT) NOT BETWEEN 10 AND 60) AS implausible_age FROM eligible_deliveries",
 'enrollment_types':"SELECT benefit_type,count(*) AS n FROM maternal_enrollment GROUP BY ALL"
}
audit={}
for label,q in queries.items():
    r=con.execute(q); cols=[x[0] for x in r.description]; audit[label]=[dict(zip(cols,row)) for row in r.fetchall()]
(COHORT/'cohort_audit.json').write_text(json.dumps(audit,indent=2,default=str))
print(json.dumps(audit,indent=2,default=str),flush=True)
con.close()
