"""Aggregate NaNDA PRISM daily tract temperatures to ZIP3 using the tract → ZIP3 weights.

Output: one parquet file per year in outputs/weather/<weights tag>/, with columns
zip3, date, tmax_c, tmin_c, weight_covered (share of the ZIP3's weight with PRISM data; should be 1).

NaNDA files use the tract vintage of their decade (tract_fips90 for 1988–1999, fips00 for 2000s,
fips10 for 2010s, fips20 for 2020+). The ZIP3 weights are on 2020 tracts, so older vintages need
a conversion table data/geography/tract{vv}_to_tract20.csv (tract_old, tract20, share): each 2020 tract's
temperature is the share-weighted mean of the older tracts that overlap it. Years whose conversion
table does not exist yet are skipped with a message. Re-running skips years already written.

Usage:
    python build_zip3_daily_prism.py --years 2020 2024
    python build_zip3_daily_prism.py --years 1988 2024 --weights tract_zip3_weights_122024.csv
"""
import argparse
import sys
import tempfile
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
import duckdb  # noqa: E402

TEMPERATURE_DIR = PROJECT / "data" / "weather"
XWALK_DIR = PROJECT / "data" / "geography"
OUT_ROOT = PROJECT / "outputs" / "weather"
PRISM_PATTERN = "nanda_PRISM_daily_Tract_{year}_01P.csv"
TEMP_SCALE = 100  # NaNDA stores °C × 100


def tract_column(path):
    with open(path, encoding="utf-8") as f:
        return f.readline().split(",")[0].strip()


def build_year(con, year, out_path):
    path = TEMPERATURE_DIR / PRISM_PATTERN.format(year=year)
    col = tract_column(path)
    vintage = col[-2:]
    src = f"read_csv('{path.as_posix()}', types={{'{col}': 'VARCHAR'}})"

    if vintage == "20":
        tract_values = f"SELECT {col} AS tract20, month, day, tmax, tmin FROM {src}"
    else:
        conversion = XWALK_DIR / f"tract{vintage}_to_tract20.csv"
        if not conversion.exists():
            return f"skipped: {col} needs {conversion.name}"
        tract_values = f"""
            SELECT c.tract20, p.month, p.day,
                   sum(c.share * p.tmax) / sum(c.share) AS tmax,
                   sum(c.share * p.tmin) / sum(c.share) AS tmin
            FROM {src} p
            JOIN read_csv('{conversion.as_posix()}', types={{'tract_old': 'VARCHAR', 'tract20': 'VARCHAR'}}) c
              ON p.{col} = c.tract_old
            GROUP BY ALL"""

    con.execute(f"""
        COPY (
            SELECT w.zip3,
                   make_date({year}, t.month, t.day) AS date,
                   sum(w.weight * t.tmax) / sum(w.weight) / {TEMP_SCALE} AS tmax_c,
                   sum(w.weight * t.tmin) / sum(w.weight) / {TEMP_SCALE} AS tmin_c,
                   sum(w.weight) AS weight_covered
            FROM ({tract_values}) t
            JOIN weights w ON t.tract20 = w.tract
            GROUP BY ALL
            ORDER BY w.zip3, date
        ) TO '{out_path.as_posix()}' (FORMAT parquet)
    """)
    n, n_zip3, min_cov = con.execute(
        f"SELECT count(*), count(DISTINCT zip3), min(weight_covered) FROM '{out_path.as_posix()}'").fetchone()
    return f"{col}: {n:,} rows, {n_zip3} ZIP3s, min weight covered {min_cov:.4f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", nargs=2, type=int, metavar=("FIRST", "LAST"), default=[1988, 2024])
    parser.add_argument("--weights", default="tract_zip3_weights_032023.csv")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--memory", default="4GB")
    args = parser.parse_args()

    out_dir = OUT_ROOT / Path(args.weights).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    spill = Path(tempfile.gettempdir()) / "duckdb_zip3_spill"
    con = duckdb.connect()
    con.execute(f"SET threads={args.threads}")
    con.execute(f"SET memory_limit='{args.memory}'")
    con.execute(f"SET temp_directory='{spill.as_posix()}'")
    con.execute(f"""CREATE TABLE weights AS SELECT zip3, tract, weight
                    FROM read_csv('{(XWALK_DIR / args.weights).as_posix()}',
                                  types={{'zip3': 'VARCHAR', 'tract': 'VARCHAR'}})""")

    for year in range(args.years[0], args.years[1] + 1):
        out_path = out_dir / f"prism_zip3_daily_{year}.parquet"
        if out_path.exists():
            print(f"{year}: exists, skipping", flush=True)
            continue
        t0 = time.time()
        msg = build_year(con, year, out_path)
        print(f"{year}: {msg} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
