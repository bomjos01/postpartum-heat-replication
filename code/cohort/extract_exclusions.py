"""Identify non-delivery pregnancy diagnoses to audit delivery classification."""
from extract_claims import ROOT,OUT,src,duckdb,log
con=duckdb.connect(str(OUT/'claims.duckdb'))
con.execute("SET memory_limit='4GB'")
con.execute("SET threads=4")
con.execute("SET preserve_insertion_order=false")
if not con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name='pregnancy_exclusions'").fetchone()[0]:
    log('Starting pregnancy exclusion diagnoses')
    con.execute(f"""CREATE TABLE pregnancy_exclusions AS
      SELECT DISTINCT hvid,visit_id,cast(date_start as date) AS date_start,replace(diagnosis_code,'.','') AS code
      FROM {src('diagnosis')}
      WHERE diagnosis_qual='ICD-10' AND left(diagnosis_code,3) IN ('O00','O01','O02','O03','O04','O07','O08')
    """)
    log('Pregnancy exclusions complete: '+str(con.execute('SELECT count(*) FROM pregnancy_exclusions').fetchone()[0]))
con.close()
