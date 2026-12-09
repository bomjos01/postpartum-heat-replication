"""Read-only source scan. Retains only records needed for the postpartum figure."""
import sys, json, time
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs' / 'cohort'
OUT.mkdir(parents=True, exist_ok=True)
con = duckdb.connect(str(OUT / 'claims.duckdb'))
con.execute("SET memory_limit='4GB'")
con.execute("SET threads=4")
con.execute("SET preserve_insertion_order=false")
con.execute(f"SET temp_directory='{(OUT / 'spill').as_posix()}'")
def log(msg):
    line = time.strftime('%Y-%m-%d %H:%M:%S ') + msg
    print(line, flush=True)
    with (OUT / 'extraction.log').open('a', encoding='utf-8') as f: f.write(line+'\n')
def src(name):
    return f"read_csv('{(ROOT/'data'/'claims'/f'{name}.csv').as_posix()}', delim='|', header=true, all_varchar=true, strict_mode=true, parallel=true)"
def build(name, sql):
    if con.execute('select count(*) from information_schema.tables where table_name=?',[name]).fetchone()[0]:
        log(name+' already complete'); return
    log('Starting '+name)
    con.execute('CREATE TABLE '+name+' AS '+sql)
    log(name+' complete: '+str(con.execute('select count(*) from '+name).fetchone()[0])+' rows')

build('birth_dx', f"""
 SELECT DISTINCT visit_id,hvid,cast(date_start as date) AS date_start,
 cast(date_end as date) AS date_end,replace(diagnosis_code,'.','') AS code
 FROM {src('diagnosis')}
 WHERE diagnosis_qual='ICD-10' AND
 (starts_with(replace(diagnosis_code,'.',''),'Z37') OR replace(diagnosis_code,'.','') IN ('O80','O82','O7582'))
""")
build('birth_px', f"""
 SELECT DISTINCT visit_id,hvid,cast(date_start as date) AS date_start,
 cast(date_end as date) AS date_end,procedure_code AS code
 FROM {src('procedure')}
 WHERE (procedure_qual='ICD-10' AND procedure_code IN
 ('10D00Z0','10D00Z1','10D00Z2','10D07Z3','10D07Z4','10D07Z5','10D07Z6','10D07Z7','10D07Z8','10E0XZZ'))
 OR (procedure_qual='CPT' AND procedure_code IN
 ('59400','59409','59410','59510','59514','59515','59610','59612','59614','59618','59620','59622'))
""")
build('hospital_visits', f"""
 SELECT visit_id,hvid,cast(date_start as date) AS date_start,cast(date_end as date) AS date_end,
 location_of_care,inpatient_ind
 FROM {src('visit')}
 WHERE (location_of_care='HOSPITAL' AND inpatient_ind='Y') OR location_of_care='HOSPITAL EMERGENCY ROOM'
""")
build('patient_geo', f"""
 SELECT hvid,gender,year_of_birth,cast(date_start as date) AS date_start,
 cast(date_end as date) AS date_end,state,zip3,death_ind,death_month
 FROM {src('patient')}
 WHERE hvid IN (SELECT hvid FROM birth_dx UNION SELECT hvid FROM birth_px)
""")
build('maternal_enrollment', f"""
 SELECT hvid,benefit_type,cast(date_start as date) AS date_start,cast(date_end as date) AS date_end
 FROM {src('enrollment')}
 WHERE hvid IN (SELECT hvid FROM birth_dx UNION SELECT hvid FROM birth_px)
""")
log('All source scans complete')
con.close()
