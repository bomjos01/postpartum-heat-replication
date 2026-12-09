"""Does general medical attendance fall on hot days, and by more for Medicaid than commercial enrollees?

Panel: outputs/attendance/panel.parquet (build_attendance_panel.py), ZIP3 × date × payer, May–September 2021–2024,
all women in the delivery sample on any enrolled day. Outcome: women with ≥1 visit of a category per 1,000 enrolled
(weighted by enrolled). Exposure: same-day ZIP3 ΔT (°C above the ZIP3 Q95 of May–September Tmax, 1988–2017), and
1[ΔT > 0] (extreme-heat day).

    rate = β_commercial · heat · 1[commercial] + β_medicaid · heat · 1[Medicaid]
           + FE(ZIP3 × payer) + FE(year × payer) + FE(day of week × payer) + FE(federal holiday × payer)
Each payer is compared with its own usual attendance in the same ZIP3, year and weekday. "lag0_7" adds ΔT lags 1–7
and reports the summed effect over days 0–7 (net of visits merely postponed by a few days). "no_dow" drops the
weekday/holiday FE. SEs clustered by ZIP3 (state alongside). Effects are reported per 1,000 and as % of each payer's
mean rate.

Writes outputs/attendance_results.csv and outputs/fig_attendance.{png,pdf}.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf
from pandas.tseries.holiday import USFederalHolidayCalendar
from scipy.stats import norm

PROJECT = Path(__file__).resolve().parents[1]
WH_AHN = PROJECT.parent
import duckdb  # noqa: E402

OUT = PROJECT / "outputs"
ZIP3_DAILY = WH_AHN / "climate_zip3" / "tract_zip3_weights_032023"
OUTCOMES = {"in_person": "Any in-person visit", "office": "Office / clinic", "hosp_outpt": "Hospital outpatient",
            "lab": "Laboratory", "ed": "Emergency department", "inpatient": "Inpatient admission",
            "telehealth": "Telehealth", "rx_fill": "Prescription fill"}
PAYERS = ["commercial", "medicaid"]
LAGS = 7
FE = {"main": "zip3^payer + year^payer + dow^payer + holiday^payer", "no_dow": "zip3^payer + year^payer"}


def climate(max_lag=LAGS):
    con = duckdb.connect()
    return con.execute(f"""
        WITH k AS (
            SELECT z.zip3, CAST(z.date AS DATE) AS date, z.tmax_c - t.q95 AS dT
            FROM read_parquet('{ZIP3_DAILY.as_posix()}/prism_zip3_daily_202*.parquet') z
            JOIN read_csv('{(OUT / 'zip3_thresholds.csv').as_posix()}', types={{'zip3': 'VARCHAR'}}) t USING (zip3))
        SELECT zip3, date, dT,
               {', '.join(f'lag(dT, {l}) OVER (PARTITION BY zip3 ORDER BY date) AS dT_l{l}' for l in range(1, max_lag + 1))}
        FROM k""").df()


def load(max_lag=LAGS):
    d = pd.read_parquet(OUT / "attendance" / "panel.parquet")
    d["zip3"] = d.zip3.astype(str)
    k = climate(max_lag)
    k["zip3"] = k.zip3.astype(str)
    d["date"] = pd.to_datetime(d.date)
    k["date"] = pd.to_datetime(k.date)
    d = d.merge(k, on=["zip3", "date"]).dropna(subset=["dT"] + [f"dT_l{l}" for l in range(1, max_lag + 1)])
    d = d[d.enrolled >= 1].copy()
    hol = USFederalHolidayCalendar().holidays(d.date.min(), d.date.max())
    d["holiday"] = d.date.isin(hol).astype(int).astype(str)
    d["dow"] = d.date.dt.dayofweek.astype(str)
    d["year"] = d.date.dt.year.astype(str)
    from fit_heatwave_event_study import zip3_geography
    d = d.merge(zip3_geography()[["zip3", "state"]], on="zip3", how="left")
    d["state"] = d.state.fillna("zip3_" + d.zip3)
    d["hot"] = (d.dT > 0).astype(float)
    for c in OUTCOMES:
        d[f"r_{c}"] = 1000 * d[c] / d.enrolled
    return d


def fit(d, y, cols, fe, label_sum):
    terms = []
    for p in PAYERS:
        for c in cols:
            d[f"{c}_{p}"] = d[c] * (d.payer == p)
            terms.append(f"{c}_{p}")
    m = pf.feols(f"{y} ~ {' + '.join(terms)} | {fe}", data=d, weights="enrolled", vcov={"CRV1": "zip3"})
    rows = []
    for cl in ["zip3", "state"]:
        if cl == "state" and d.state.isna().any():
            continue
        m.vcov({"CRV1": cl})
        b = m.coef()
        V = pd.DataFrame(m._vcov, index=m._coefnames, columns=m._coefnames)
        a = {p: pd.Series(0.0, index=m._coefnames) for p in PAYERS}
        for p in PAYERS:
            a[p][[f"{c}_{p}" for c in cols]] = 1.0
        a["commercial_minus_medicaid"] = a["commercial"] - a["medicaid"]
        for g, w in a.items():
            est, se = float(w @ b), float(np.sqrt(w @ V @ w))
            rows.append(dict(cluster=cl, group=g, estimate=est, se=se, n=m._N, term=label_sum))
    return rows


def main():
    warnings.filterwarnings("ignore")
    t0 = time.time()
    d = load()
    base = {c: (d.groupby("payer").apply(lambda g: 1000 * g[c].sum() / g.enrolled.sum())).to_dict() for c in OUTCOMES}
    print(f"{len(d):,} cells, {d.zip3.nunique()} ZIP3s, {d.date.nunique()} days; enrolled woman-days by payer "
          f"{d.groupby('payer').enrolled.sum().to_dict()}; hot-day share {d.hot.mean():.3f}", flush=True)
    print(pd.DataFrame(base).round(2).to_string(), flush=True)
    lagcols = ["dT"] + [f"dT_l{l}" for l in range(1, LAGS + 1)]
    rows = []
    for c in OUTCOMES:
        y = f"r_{c}"
        for model, cols, fe in [("dT_same_day", ["dT"], FE["main"]), ("hot_same_day", ["hot"], FE["main"]),
                                ("dT_lag0_7", lagcols, FE["main"]), ("dT_same_day_no_dow", ["dT"], FE["no_dow"])]:
            for r in fit(d, y, cols, fe, model):
                rows.append(dict(outcome=c, model=model, **r))
        print(f"{c} ({time.time() - t0:.0f}s)", flush=True)
    res = pd.DataFrame(rows)
    res["ci_low"], res["ci_high"] = res.estimate - 1.96 * res.se, res.estimate + 1.96 * res.se
    res["p"] = 2 * (1 - norm.cdf((res.estimate / res.se).abs()))
    res["baseline_per1000"] = [base[o].get(g) for o, g in zip(res.outcome, res.group)]
    for k in ["estimate", "ci_low", "ci_high"]:
        res[f"{k}_pct"] = 100 * res[k] / res.baseline_per1000
    res.to_csv(OUT / "attendance_results.csv", index=False)
    pd.set_option("display.width", 250)
    print(res[res.cluster == "zip3"][["outcome", "model", "group", "baseline_per1000", "estimate", "ci_low", "ci_high",
                                      "p", "estimate_pct", "ci_low_pct", "ci_high_pct"]].round(4).to_string(index=False))
    figure(res)
    print(f"({time.time() - t0:.0f}s)")


def figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"commercial": ("Commercial", "#2a78d6", "o"), "medicaid": ("Medicaid", "#eb6834", "s")}
    r = res[(res.cluster == "zip3") & res.group.isin(PAYERS)]
    panels = [("dT_same_day", "Same day, per 1 °C ΔT"), ("hot_same_day", "Same day, extreme-heat day (ΔT > 0)"),
              ("dT_lag0_7", "Days 0–7 summed, per 1 °C ΔT")]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.6), sharey=True)
    ys = list(range(len(OUTCOMES)))[::-1]
    for ax, (model, title) in zip(axes, panels):
        ax.axvline(0, color="#6b6a64", lw=0.8)
        for y in ys:
            ax.axhline(y - 0.5, color="#d9d8d2", lw=0.5, zorder=0)
        for dy, (p, (name, col, mk)) in zip([0.15, -0.15], colors.items()):
            for y, o in zip(ys, OUTCOMES):
                x = r[(r.outcome == o) & (r.model == model) & (r.group == p)].iloc[0]
                ax.plot([x.ci_low_pct, x.ci_high_pct], [y + dy] * 2, color=col, lw=2, solid_capstyle="round")
                ax.plot(x.estimate_pct, y + dy, marker=mk, ms=6, color=col, mec="white", mew=1,
                        label=name if (y == ys[0] and model == panels[0][0]) else None)
        ax.set_title(title, fontsize=8.5, loc="left", color="#1f1f1e")
        ax.set_xlabel("Change relative to payer's usual rate (%)", fontsize=7.5, color="#6b6a64")
        ax.tick_params(labelsize=7.5, colors="#6b6a64", length=0)
        for s in ["top", "right", "left"]:
            ax.spines[s].set_visible(False)
    axes[0].set_yticks(ys, list(OUTCOMES.values()), fontsize=8, color="#1f1f1e")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"fig_attendance.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
