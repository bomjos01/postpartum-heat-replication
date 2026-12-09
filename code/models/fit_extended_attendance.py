"""Fit the extended attendance windows described in the robustness analyses.

Use the same complete 20-day temperature history for each window and keep the
enrollment weights, payer-interacted fixed effects and ZIP3 clustering used for Figure 3.
"""
from pathlib import Path

import pandas as pd
from scipy.stats import norm

from fit_attendance import FE, PAYERS, fit, load


def main():
    windows = (3, 7, 10, 15, 20)
    outcomes = ("in_person", "office", "ed", "hosp_outpt", "rx_fill")
    data = load(max_lag=max(windows))
    totals = data.groupby("payer")[[*outcomes, "enrolled"]].sum()
    baseline = totals[list(outcomes)].div(totals.enrolled, axis="index") * 1000
    rows = []
    for outcome in outcomes:
        for window in windows:
            terms = ["dT", *(f"dT_l{lag}" for lag in range(1, window + 1))]
            model = f"dT_lag0_{window}"
            for row in fit(data, f"r_{outcome}", terms, FE["main"], model):
                estimate, se = row["estimate"], row["se"]
                group = row["group"]
                row.update(outcome=outcome, model=model, ci_low=estimate - 1.96 * se,
                           ci_high=estimate + 1.96 * se, p=2 * norm.sf(abs(estimate / se)))
                if group in PAYERS:
                    row["baseline_per1000"] = baseline.at[group, outcome]
                    for field in ("estimate", "ci_low", "ci_high"):
                        row[f"{field}_pct"] = 100 * row[field] / row["baseline_per1000"]
                rows.append(row)
    target = Path(__file__).resolve().parents[2] / "outputs" / "extended_attendance_results.csv"
    pd.DataFrame(rows).to_csv(target, index=False)


if __name__ == "__main__":
    main()
