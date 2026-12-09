"""Build tract → ZIP3 weights from the HUD-USPS TRACT-ZIP crosswalk and 2020 Census housing units.

Each tract's 2020 housing units are split across ZIP codes by the HUD residential ratio
(share of the tract's residential addresses in each ZIP). Allocated housing units are summed by
ZIP3 and normalized, so a ZIP3's temperature is the average of its tracts weighted by where
its residents live:

    weight(tract | ZIP3) = Σ_{zip in ZIP3} res_ratio(tract, zip) × housing_units(tract)
                           / Σ over all tracts of the same quantity

ZIP3s with no residential addresses fall back to the total-address ratio (flagged in the output).

Inputs (data/geography/): TRACT-ZIP_<MMYYYY>.xlsx, ZIP-TRACT_<MMYYYY>.xlsx (check only),
census2020_tract_housing.csv (from build_census_tract_inputs.py).
Outputs (data/geography/): tract_zip3_weights_<MMYYYY>.csv and tract_zip3_weights_<MMYYYY>_checks.json.

Usage:
    python build_tract_zip3_weights.py                      # primary quarter (2023 Q1)
    python build_tract_zip3_weights.py --quarter 122024     # sensitivity quarter
    python build_tract_zip3_weights.py --compare 032023 122024
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
XWALK_DIR = PROJECT / "data" / "geography"
CLAIMS_DB = PROJECT / "outputs" / "cohort" / "claims.duckdb"


def read_hud(name):
    """Read a HUD crosswalk workbook. In the TRACT-ZIP file the `geoid` column is the 5-digit ZIP."""
    df = pd.read_excel(XWALK_DIR / name, dtype=str)
    for col in ["res_ratio", "bus_ratio", "oth_ratio", "tot_ratio"]:
        df[col] = df[col].astype(float)
    return df


def harmonize_connecticut(xw, housing):
    """Map Connecticut planning-region tract codes back to 2020 county-based GEOIDs.

    From 2022, Census (and later HUD releases) code Connecticut tracts by planning region (county
    codes 110–190) instead of the 2020 counties used by PRISM and the 2020 Census. The 6-digit tract
    number is unchanged, and it is unique statewide apart from zero-housing water tracts, which are
    left unmapped.
    """
    ct = housing.loc[housing.geoid.str[:2] == "09", "geoid"]
    t6 = ct.str[5:]
    lookup = dict(zip(t6[~t6.duplicated(keep=False)], ct[~t6.duplicated(keep=False)]))
    new_codes = (xw.tract.str[:2] == "09") & ~xw.tract.isin(set(ct))
    xw.loc[new_codes, "tract"] = xw.loc[new_codes, "tract"].str[5:].map(lookup)
    return xw.dropna(subset=["tract"]), int(new_codes.sum())


def build_weights(quarter):
    xw = read_hud(f"TRACT-ZIP_{quarter}.xlsx").rename(columns={"geoid": "zip"})
    housing = pd.read_csv(XWALK_DIR / "census2020_tract_housing.csv", dtype={"geoid": str})
    xw, n_ct = harmonize_connecticut(xw, housing)
    if n_ct:
        print(f"Connecticut: remapped {n_ct:,} planning-region tract rows to 2020 county-based GEOIDs")
    xw = xw.merge(housing.rename(columns={"geoid": "tract"}), on="tract", how="inner")  # contiguous US + DC
    xw["zip3"] = xw["zip"].str[:3]
    xw["alloc_res"] = xw.res_ratio * xw.housing_units
    xw["alloc_tot"] = xw.tot_ratio * xw.housing_units

    pieces = xw.groupby(["zip3", "tract"], as_index=False)[["alloc_res", "alloc_tot"]].sum()
    totals = pieces.groupby("zip3")[["alloc_res", "alloc_tot"]].transform("sum")
    use_res = totals.alloc_res > 0
    pieces["weight_basis"] = np.where(use_res, "residential", "total_addresses")
    pieces["alloc_housing_units"] = np.where(use_res, pieces.alloc_res, pieces.alloc_tot)
    pieces["weight"] = pieces.alloc_housing_units / np.where(use_res, totals.alloc_res, totals.alloc_tot)
    weights = pieces.loc[pieces.weight > 0, ["zip3", "tract", "weight", "alloc_housing_units", "weight_basis"]]
    return weights.sort_values(["zip3", "weight"], ascending=[True, False]), xw, housing


def check_against_zip_tract(xw, quarter):
    """Predict ZIP-TRACT residential ratios from TRACT-ZIP × housing units and compare with HUD's file."""
    zt = read_hud(f"ZIP-TRACT_{quarter}.xlsx").rename(columns={"geoid": "tract"})
    pred = xw.groupby(["zip", "tract"], as_index=False).alloc_res.sum()
    pred["pred_ratio"] = pred.alloc_res / pred.groupby("zip").alloc_res.transform("sum")
    both = zt.merge(pred, on=["zip", "tract"], how="inner").dropna(subset=["pred_ratio"])
    diff = (both.pred_ratio - both.res_ratio).abs()
    return dict(pairs_compared=int(len(both)),
                median_abs_diff=round(float(diff.median()), 4),
                p95_abs_diff=round(float(diff.quantile(0.95)), 4),
                correlation=round(float(both.pred_ratio.corr(both.res_ratio)), 4))


def claims_coverage(weights):
    """Share of claims patients whose ZIP3 has weights; list the uncovered ZIP3s."""
    import sys
    import duckdb
    con = duckdb.connect(str(CLAIMS_DB), read_only=True)
    counts = con.execute("SELECT zip3, count(DISTINCT hvid) AS patients FROM patient_geo GROUP BY 1").df()
    con.close()
    counts["covered"] = counts.zip3.isin(set(weights.zip3))
    uncovered = counts[~counts.covered].sort_values("patients", ascending=False)
    return dict(claims_zip3=int(counts.zip3.notna().sum()),
                covered_zip3=int(counts.covered.sum()),
                patient_share_covered=round(float(counts.loc[counts.covered, "patients"].sum() / counts.patients.sum()), 4),
                uncovered_top=uncovered.head(25).astype({"patients": int}).to_dict("records"))


def compare(q1, q2):
    a = pd.read_csv(XWALK_DIR / f"tract_zip3_weights_{q1}.csv", dtype={"zip3": str, "tract": str})
    b = pd.read_csv(XWALK_DIR / f"tract_zip3_weights_{q2}.csv", dtype={"zip3": str, "tract": str})
    m = a.merge(b, on=["zip3", "tract"], how="outer", suffixes=("_a", "_b")).fillna({"weight_a": 0, "weight_b": 0})
    tvd = m.assign(d=(m.weight_a - m.weight_b).abs()).groupby("zip3").d.sum() / 2  # total variation distance
    print(f"ZIP3s compared: {tvd.size}; weight shift (total variation distance) "
          f"median {tvd.median():.4f}, 95th pct {tvd.quantile(0.95):.4f}, max {tvd.max():.4f} ({tvd.idxmax()})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quarter", default="032023", help="HUD release as MMYYYY (default 032023)")
    parser.add_argument("--compare", nargs=2, metavar=("Q1", "Q2"), help="compare two built weight files")
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
        return

    weights, xw, housing = build_weights(args.quarter)
    out = XWALK_DIR / f"tract_zip3_weights_{args.quarter}.csv"
    weights.to_csv(out, index=False)

    sums = weights.groupby("zip3").weight.sum()
    resident_tracts = set(housing.loc[housing.housing_units > 0, "geoid"])
    checks = dict(
        quarter=args.quarter,
        zip3=int(weights.zip3.nunique()),
        tracts=int(weights.tract.nunique()),
        rows=int(len(weights)),
        weights_sum_to_one=bool(np.allclose(sums, 1)),
        zip3_on_total_address_fallback=sorted(weights.loc[weights.weight_basis != "residential", "zip3"].unique().tolist()),
        resident_tracts_without_weight=int(len(resident_tracts - set(weights.tract))),
        housing_units_allocated_share=round(float(weights.alloc_housing_units[weights.weight_basis == "residential"].sum()
                                                  / housing.housing_units.sum()), 4),
        zip_tract_consistency=check_against_zip_tract(xw, args.quarter),
        claims=claims_coverage(weights),
    )
    (XWALK_DIR / f"tract_zip3_weights_{args.quarter}_checks.json").write_text(json.dumps(checks, indent=2))
    print(json.dumps({k: v for k, v in checks.items() if k != "claims"}, indent=2))
    print(json.dumps({k: v for k, v in checks["claims"].items() if k != "uncovered_top"}, indent=2))
    print("Top uncovered claims ZIP3s:", checks["claims"]["uncovered_top"][:12])


if __name__ == "__main__":
    main()
