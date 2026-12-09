"""Fit the four-term attendance distributed-lag model on the original sample."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from fit_attendance import FE, PAYERS, fit, load  # noqa: E402


OUTCOMES = ("in_person", "office", "ed", "hosp_outpt", "rx_fill")
MODEL = "dT_lag0_3"
EXPOSURES = ["dT", "dT_l1", "dT_l2", "dT_l3"]


def main():
    original = pd.read_csv(HERE.parent / "attendance_results.csv")
    reference = original[original.model.eq("dT_lag0_7") & original.outcome.isin(OUTCOMES)]
    # The original loader requires complete temperatures through lag seven for every model.
    data = load()
    print(f"Loaded {len(data):,} ZIP3–day–payer cells", flush=True)
    counts = data.groupby("payer", observed=True)[["enrolled", *OUTCOMES]].sum()
    baseline = 1000 * counts[list(OUTCOMES)].div(counts["enrolled"], axis="index")

    rows = []
    for outcome in OUTCOMES:
        fitted = fit(data, f"r_{outcome}", EXPOSURES, FE["main"], MODEL)
        rows.extend({"outcome": outcome, "model": MODEL, **row} for row in fitted)
        print(f"Fit {outcome}", flush=True)

    results = pd.DataFrame(rows)
    results["ci_low"] = results.estimate - 1.96 * results.se
    results["ci_high"] = results.estimate + 1.96 * results.se
    results["p"] = 2 * norm.sf((results.estimate / results.se).abs())
    results["baseline_per1000"] = [
        baseline.at[group, outcome] if group in PAYERS else np.nan
        for outcome, group in zip(results.outcome, results.group)
    ]
    for field in ("estimate", "ci_low", "ci_high"):
        results[f"{field}_pct"] = 100 * results[field] / results.baseline_per1000

    key = ["outcome", "cluster", "group"]
    actual = results.set_index(key, verify_integrity=True).sort_index()
    expected = reference.set_index(key, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(actual.index, expected.index)
    np.testing.assert_array_equal(actual.n, expected.n)
    np.testing.assert_allclose(actual.baseline_per1000, expected.baseline_per1000, rtol=1e-12, equal_nan=True)
    if not (np.isfinite(results.se) & (results.se > 0)).all():
        raise ValueError("Every fitted contrast must have a finite, positive standard error")

    results[original.columns].to_csv(HERE / "lag03_attendance_results.csv", index=False)
    print(results.loc[results.cluster.eq("zip3") & results.group.isin(PAYERS),
                      ["outcome", "group", "estimate_pct", "ci_low_pct", "ci_high_pct"]]
          .round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
