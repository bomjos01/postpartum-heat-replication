"""Build older-tract → 2020-tract conversion tables from Census tract relationship files.

NaNDA PRISM files use the tract vintage of their decade (1990, 2000, 2010, 2020 boundaries).
To put every year on 2020 tracts, each 2020 tract's temperature is estimated as the mean of the
older tracts overlapping it, weighted by the share of the 2020 tract's land area each covers:

    share(old, t20) = land area(old ∩ t20) / land area(t20)

2000 and 1990 tracts are chained through intermediate vintages (1990 → 2000 → 2010 → 2020),
multiplying shares along each path. Slivers below MIN_SHARE (boundary-alignment noise) are dropped.

Sources (U.S. Census Bureau, public):
  2010 → 2020: rel2020/tract/tab20_tract20_tract10_natl.txt (pipe-delimited, AREALAND_PART)
  2000 → 2010: rel/trf_txt/us2010trf.txt (comma-delimited, no header, AREALANDPT)
  1990 → 2000: relfiles/tract/<st>/<st><fips>pop.txt (fixed width; shared land area in 1000 m²)

Outputs (data/geography/): tract10_to_tract20.csv, tract00_to_tract20.csv, tract90_to_tract20.csv
with columns tract_old, tract20, share.
"""
import io
import urllib.request
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
XWALK_DIR = PROJECT / "data" / "geography"
CENSUS = "https://www2.census.gov/geo"
REL_10_20 = f"{CENSUS}/docs/maps-data/data/rel2020/tract/tab20_tract20_tract10_natl.txt"
REL_00_10 = f"{CENSUS}/docs/maps-data/data/rel/trf_txt/us2010trf.txt"
REL_90_00 = CENSUS + "/relfiles/tract/{st}/{st}{fips}pop.txt"
MIN_SHARE = 0.001

# 48 contiguous states + DC: postal abbreviation → state FIPS (both appear in the 1990–2000 file names)
STATES = {"al": "01", "az": "04", "ar": "05", "ca": "06", "co": "08", "ct": "09", "de": "10",
          "dc": "11", "fl": "12", "ga": "13", "id": "16", "il": "17", "in": "18", "ia": "19",
          "ks": "20", "ky": "21", "la": "22", "me": "23", "md": "24", "ma": "25", "mi": "26",
          "mn": "27", "ms": "28", "mo": "29", "mt": "30", "ne": "31", "nv": "32", "nh": "33",
          "nj": "34", "nm": "35", "ny": "36", "nc": "37", "nd": "38", "oh": "39", "ok": "40",
          "or": "41", "pa": "42", "ri": "44", "sc": "45", "sd": "46", "tn": "47", "tx": "48",
          "ut": "49", "vt": "50", "va": "51", "wa": "53", "wv": "54", "wi": "55", "wy": "56"}

# us2010trf.txt fields (0-based): GEOID00 = 3, GEOID10 = 12, AREALAND10 = 17, AREALANDPT = 19
TRF_GEOID00, TRF_GEOID10, TRF_AREALAND10, TRF_AREALANDPT = 3, 12, 17, 19
# <st>20pop.txt fixed-width layout (1-based columns 1–11, 26–36, 60–73): 1990 tract, 2000 tract,
# shared land area (1000 m²). Columns 51–59 hold shared population, not used here.
POP_COLSPECS = [(0, 11), (25, 36), (59, 73)]


def fetch_text(url):
    with urllib.request.urlopen(url, timeout=600) as r:
        return r.read().decode("latin-1")


def shares(df, old, new, part_area):
    """Share of each new tract's land area covered by each old tract."""
    df = df[df[part_area] > 0]
    total = df.groupby(new)[part_area].transform("sum")
    return pd.DataFrame({"tract_old": df[old], "tract_new": df[new], "share": df[part_area] / total})


def chain(first, second):
    """Compose old → mid and mid → new share tables into old → new."""
    m = first.merge(second, left_on="tract_new", right_on="tract_old", suffixes=("", "_2"))
    out = (m.assign(share=m.share * m.share_2)
             .groupby(["tract_old", "tract_new_2"], as_index=False).share.sum()
             .rename(columns={"tract_new_2": "tract_new"}))
    return out


def finalize(table, name):
    table = table[table.share >= MIN_SHARE]
    table = table.assign(share=table.share / table.groupby("tract_new").share.transform("sum"))
    table = table.rename(columns={"tract_new": "tract20"})[["tract_old", "tract20", "share"]]
    table.to_csv(XWALK_DIR / name, index=False)
    print(f"{name}: {len(table):,} rows, {table.tract_old.nunique():,} old tracts to "
          f"{table.tract20.nunique():,} 2020 tracts", flush=True)


def main():
    rel_10_20 = pd.read_csv(io.StringIO(fetch_text(REL_10_20)), sep="|", dtype=str)
    rel_10_20["AREALAND_PART"] = rel_10_20.AREALAND_PART.astype(float)
    rel_10_20 = rel_10_20.dropna(subset=["GEOID_TRACT_10", "GEOID_TRACT_20"])
    s10_20 = shares(rel_10_20, "GEOID_TRACT_10", "GEOID_TRACT_20", "AREALAND_PART")
    finalize(s10_20, "tract10_to_tract20.csv")

    trf = pd.read_csv(io.StringIO(fetch_text(REL_00_10)), header=None, dtype=str)
    trf = trf[[TRF_GEOID00, TRF_GEOID10, TRF_AREALANDPT]].set_axis(["g00", "g10", "area"], axis=1)
    trf["area"] = trf.area.astype(float)
    s00_10 = shares(trf, "g00", "g10", "area")
    s00_20 = chain(s00_10, s10_20)
    finalize(s00_20, "tract00_to_tract20.csv")

    frames = []
    for st, fips in STATES.items():
        text = fetch_text(REL_90_00.format(st=st, fips=fips))
        df = pd.read_fwf(io.StringIO(text), colspecs=POP_COLSPECS, header=None, dtype=str,
                         names=["g90", "g00", "area"])
        frames.append(df)
    rel_90_00 = pd.concat(frames, ignore_index=True).dropna(subset=["g90", "g00"])
    rel_90_00["area"] = pd.to_numeric(rel_90_00.area, errors="coerce").fillna(0)
    s90_00 = shares(rel_90_00, "g90", "g00", "area")
    s90_20 = chain(chain(s90_00, s00_10), s10_20)
    finalize(s90_20, "tract90_to_tract20.csv")


if __name__ == "__main__":
    main()
