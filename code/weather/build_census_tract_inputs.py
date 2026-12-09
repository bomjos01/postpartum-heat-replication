"""Build 2020 census-tract inputs for the tract → ZIP3 and grid → tract linkages.

Writes to data/geography/:
  census2020_tract_housing.csv   tract GEOID, total and occupied housing units (2020 P.L. 94-171, table H1)
  census2020_tract_centroids.csv tract GEOID, internal point latitude/longitude (2020 Gazetteer)

Housing units weight each tract's share of a ZIP3 (with the HUD TRACT-ZIP residential ratios).
Centroids assign each tract to a NEX-GDDP-CMIP6 grid cell. Only the 48 contiguous states + DC are kept,
matching the NaNDA PRISM tract files. Raw downloads are staged in a temp folder and deleted.
"""
import io
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT / "data" / "geography"
PL_URL = ("https://www2.census.gov/programs-surveys/decennial/2020/data/"
          "01-Redistricting_File--PL_94-171/{name}/{abbr}2020.pl.zip")
GAZ_URL = ("https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2020_Gazetteer/"
           "2020_Gaz_tracts_national.zip")

STATES = {
    "AL": "Alabama", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
    "CT": "Connecticut", "DE": "Delaware", "DC": "District_of_Columbia", "FL": "Florida",
    "GA": "Georgia", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa",
    "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland",
    "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi",
    "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada", "NH": "New_Hampshire",
    "NJ": "New_Jersey", "NM": "New_Mexico", "NY": "New_York", "NC": "North_Carolina",
    "ND": "North_Dakota", "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania",
    "RI": "Rhode_Island", "SC": "South_Carolina", "SD": "South_Dakota", "TN": "Tennessee",
    "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
    "WV": "West_Virginia", "WI": "Wisconsin", "WY": "Wyoming",
}

# P.L. 94-171 geoheader (pipe-delimited, no header): SUMLEV is field 3, GEOCOMP field 5,
# LOGRECNO field 8, GEOCODE field 10. Segment 2 holds P3 (71 cells), P4 (73) and H1 (3),
# after 5 identifier fields, so H1 occupies the last three columns.
GEO_SUMLEV, GEO_GEOCOMP, GEO_LOGRECNO, GEO_GEOCODE = 2, 4, 7, 9
SEG2_COLUMNS = 5 + 71 + 73 + 3


def download(url, dest):
    with urllib.request.urlopen(url, timeout=600) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)


def state_tract_housing(abbr, name, staging):
    zip_path = staging / f"{abbr.lower()}2020.pl.zip"
    download(PL_URL.format(name=name, abbr=abbr.lower()), zip_path)
    with zipfile.ZipFile(zip_path) as z:
        geo_name = next(n for n in z.namelist() if n.endswith("geo2020.pl"))
        seg_name = next(n for n in z.namelist() if n.endswith("000022020.pl"))
        geo = pd.read_csv(io.BytesIO(z.read(geo_name)), sep="|", header=None, dtype=str,
                          encoding="latin-1", usecols=[GEO_SUMLEV, GEO_GEOCOMP, GEO_LOGRECNO, GEO_GEOCODE])
        seg = pd.read_csv(io.BytesIO(z.read(seg_name)), sep="|", header=None, dtype=str)
    zip_path.unlink()
    if seg.shape[1] != SEG2_COLUMNS:
        raise ValueError(f"{abbr}: segment 2 has {seg.shape[1]} columns, expected {SEG2_COLUMNS}")
    geo.columns = ["sumlev", "geocomp", "logrecno", "geoid"]
    tracts = geo[(geo.sumlev == "140") & (geo.geocomp == "00")]
    h1 = seg.iloc[:, [4, -3, -2]].set_axis(["logrecno", "housing_units", "occupied_units"], axis=1)
    out = tracts.merge(h1, on="logrecno", how="left")[["geoid", "housing_units", "occupied_units"]]
    return out.astype({"housing_units": int, "occupied_units": int})


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="census_pl_"))
    try:
        frames = []
        for abbr, name in STATES.items():
            frames.append(state_tract_housing(abbr, name, staging))
            print(f"{abbr}: {len(frames[-1]):,} tracts, {frames[-1].housing_units.sum():,} housing units", flush=True)
        housing = pd.concat(frames, ignore_index=True)
        housing.to_csv(OUT_DIR / "census2020_tract_housing.csv", index=False)
        print(f"Total: {len(housing):,} tracts, {housing.housing_units.sum():,} housing units")

        gaz_zip = staging / "gaz.zip"
        download(GAZ_URL, gaz_zip)
        with zipfile.ZipFile(gaz_zip) as z:
            gaz = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), sep="\t", dtype={"GEOID": str})
        gaz.columns = gaz.columns.str.strip()
        gaz = gaz[gaz.USPS.isin(STATES)]
        gaz = gaz.rename(columns={"GEOID": "geoid", "INTPTLAT": "lat", "INTPTLONG": "lon"})
        gaz[["geoid", "lat", "lon"]].to_csv(OUT_DIR / "census2020_tract_centroids.csv", index=False)
        print(f"Centroids: {len(gaz):,} tracts")
    finally:
        shutil.rmtree(staging, ignore_errors=True)


if __name__ == "__main__":
    main()
