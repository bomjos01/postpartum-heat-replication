"""Individual-level 60-day ED model (fit_individual_ed60.py) with heat split by payer.

    any_ED_60 (pp) = β_commercial · heat · 1[commercial] + β_medicaid · heat · 1[Medicaid]
                     + payer + age group + race/ethnicity + fixed effects
Commercial and managed Medicaid deliveries only (both payers excluded). Heat over days 1–60: mean_dT, deg_days,
hot_days (see fit_individual_ed60.py). Fixed-effect specifications:
  specified + month        ZIP3 + discharge year + discharge month (requested comparison)
  payer-specific           ZIP3 × payer + discharge year × payer + discharge month × payer
                           (each payer has its own place, trend and seasonal pattern)
  ZIP3 × month, payer      ZIP3 × discharge month × payer + discharge year-month × payer
SEs clustered by ZIP3 (state clustering alongside).

Usage: python fit_individual_ed60_payer.py [all | warm | warm_wide] [outcome]
  outcome    outcome_events label for the 60-day binary outcome (default ed_visit; e.g. complication)
  all        all deliveries
  warm       discharged May–August, so the 60-day window falls within May–October; adds the originally
             specified ZIP3 + year FE model (no month FE), since season matters less within the warm months
  warm_wide  discharged April–September
Writes outputs/individual_ed60_payer_results[_<sample>][_<outcome>].csv (ED visits keep the original names).
"""
import sys
import time
import warnings

import pandas as pd
import pyfixest as pf
from scipy.stats import norm

from fit_individual_ed60 import COVARIATES, EXPOSURES, OUT, add_outcome, prepare

SPECS = {
    "ZIP3 + year + month FE": "zip3 + year + month",
    "payer-specific ZIP3, year, month FE": "zip3^payer + year^payer + month^payer",
    "payer-specific ZIP3 × month + year-month FE": "zip3^month^payer + ym^payer",
}
PAYERS = ["commercial", "medicaid"]
SAMPLES = {"all": None, "warm": [5, 6, 7, 8], "warm_wide": [4, 5, 6, 7, 8, 9]}


def main():
    warnings.filterwarnings("ignore")
    t0 = time.time()
    sample = sys.argv[1] if len(sys.argv) > 1 else "all"
    outcome = sys.argv[2] if len(sys.argv) > 2 else "ed_visit"
    d = pd.read_parquet(OUT / "individual_ed60.parquet")
    if outcome != "ed_visit":
        d = add_outcome(d, outcome)
    d = prepare(d)
    y = "any_ed60" if outcome == "ed_visit" else f"any_{outcome}60"
    if y != "any_ed60":
        d[y] = 100 * d[y]
    specs = SPECS
    if SAMPLES[sample]:
        d = d[d.discharge.dt.month.isin(SAMPLES[sample])]
        specs = {"specified: ZIP3 + year FE": "zip3 + year", **SPECS}
    d = d[d.pay_type.isin(["COMMERCIAL", "MANAGED MEDICAID"])].copy()
    d["payer"] = d.pay_type.map({"COMMERCIAL": "commercial", "MANAGED MEDICAID": "medicaid"})
    base = d.groupby("payer")[y].mean()
    print(f"{len(d):,} deliveries; {y} (%): {base.round(2).to_dict()}", flush=True)
    rows = []
    for spec, fe in specs.items():
        for exposure in EXPOSURES:
            terms = []
            for p in PAYERS:
                d[f"x_{p}"] = d[exposure] * (d.payer == p)
                terms.append(f"x_{p}")
            m = pf.feols(f"{y} ~ {' + '.join(terms)} + {' + '.join(COVARIATES)} | {fe}", data=d,
                         vcov={"CRV1": "zip3"})
            for cluster in ["zip3", "state"]:
                if cluster == "state":
                    m.vcov({"CRV1": "state"})
                coef = m.coef()
                v = pd.DataFrame(m._vcov, index=m._coefnames, columns=m._coefnames)
                ests = {p: (coef[f"x_{p}"], v.loc[f"x_{p}", f"x_{p}"] ** 0.5) for p in PAYERS}
                diff = coef["x_commercial"] - coef["x_medicaid"]
                dse = (v.loc["x_commercial", "x_commercial"] + v.loc["x_medicaid", "x_medicaid"]
                       - 2 * v.loc["x_commercial", "x_medicaid"]) ** 0.5
                ests["commercial_minus_medicaid"] = (diff, dse)
                for g, (est, se) in ests.items():
                    rows.append(dict(spec=spec, exposure=exposure, cluster=cluster, group=g, estimate_pp=est, se=se,
                                     ci_low=est - 1.96 * se, ci_high=est + 1.96 * se, p=2 * (1 - norm.cdf(abs(est / se))),
                                     baseline_pct=base.get(g), sd_exposure=d.loc[d.payer == g, exposure].std()
                                     if g in PAYERS else None, n=m._N))
            print(f"{spec} {exposure} ({time.time() - t0:.0f}s)", flush=True)
    res = pd.DataFrame(rows)
    res["relative_pct"] = 100 * res.estimate_pp / res.baseline_pct
    suffix = ("" if sample == "all" else f"_{sample}") + ("" if outcome == "ed_visit" else f"_{outcome}")
    res.to_csv(OUT / f"individual_ed60_payer_results{suffix}.csv", index=False)
    print(res[res.cluster == "zip3"][["spec", "exposure", "group", "estimate_pp", "ci_low", "ci_high", "p",
                                      "relative_pct"]].round(4).to_string(index=False))
    print(res[res.cluster == "state"][["spec", "exposure", "group", "estimate_pp", "ci_low", "ci_high", "p"]]
          .round(4).to_string(index=False))
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
