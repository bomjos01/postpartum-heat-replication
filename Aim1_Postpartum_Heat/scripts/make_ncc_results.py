"""Nature Climate Change draft: collect the specified models and draw the coefficient plots.

Specification (all models): deliveries discharged May–August 2021–2024 (warm season), commercial or managed
Medicaid; linear probability models with ZIP3 + year fixed effects and payer, age group and race/ethnicity;
heat terms interacted with payer; SEs clustered by ZIP3 (state clustering kept alongside).

Models (outcome × timing), each split by payer:
  60-day period   delivery level; any outcome in days 1–60 vs mean ΔT over days 1–60 (fit_individual_ed60_payer.py warm)
  same day        mother-day level; outcome on day t vs ΔT on day t       (fit_individual_day.py <outcome> A)
  next 3 days     mother-day level; any outcome on days t+1…t+3 vs ΔT on day t (… A 3)
  next 7 days     mother-day level; any outcome on days t+1…t+7 vs ΔT on day t (… A 7)
Outcomes: ED visits; complications requiring emergency or inpatient care.
Main exposure: ΔT = Tmax − ZIP3 Q95. Appendix exposures: extreme-heat day(s) and degrees above threshold.

Also writes outputs/ncc_sample.json (sample sizes, ΔT distribution) and outputs/ncc_table1.csv (characteristics
by payer). Writes outputs/ncc_results.csv and figures outputs/fig_ncc_main.{png,pdf} (ΔT, % of baseline),
outputs/fig_ncc_absolute.{png,pdf} (ΔT, absolute) and outputs/fig_ncc_alt_exposures.{png,pdf}.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "outputs"
OUTCOMES = {"ed_visit": "ED visits", "complication": "Complications (emergency or inpatient care)"}
TIMINGS = [("60day", "60-day period"), ("day0", "Same day"),
           ("next3", "Next 3 days"), ("next7", "Next 7 days")]
# exposure names in the source files: (60-day model, mother-day models)
EXPOSURES = {"dT": ("mean_dT", "dT"), "hot": ("hot_days", "hot"), "above": ("deg_days", "hinge")}
EXPOSURE_LABELS = {"dT": "per 1 °C ΔT", "hot": "per extreme-heat day", "above": "per 1 °C above threshold"}
SIXTY_DAY_LABELS = {"dT": "60-day period\n(mean ΔT, days 1–60)", "hot": "60-day period\n(per extreme-heat day)",
                    "above": "60-day period\n(per degree-day\nabove threshold)"}
PAYERS = {"commercial": ("Commercial", "#2a78d6", "o"), "medicaid": ("Medicaid", "#eb6834", "s")}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#d9d8d2"


def collect():
    rows = []
    for outcome in OUTCOMES:
        f = OUT / ("individual_ed60_payer_results_warm.csv" if outcome == "ed_visit"
                   else f"individual_ed60_payer_results_warm_{outcome}.csv")
        r = pd.read_csv(f)
        r = r[r.spec.str.startswith("specified")]
        for key, (src, _) in EXPOSURES.items():
            for _, x in r[r.exposure == src].iterrows():
                rows.append(dict(outcome=outcome, timing="60day", exposure=key, cluster=x.cluster, group=x.group,
                                 estimate=x.estimate_pp, ci_low=x.ci_low, ci_high=x.ci_high, p=x.p,
                                 baseline=x.baseline_pct, unit="percentage points", n=x.n))
        for timing, suffix in [("day0", ""), ("next3", "_next3"), ("next7", "_next7")]:
            r = pd.read_csv(OUT / f"individual_day_{outcome}{suffix}_results.csv")
            r = r[r.spec.str.startswith("A ")]
            for key, (_, src) in EXPOSURES.items():
                for _, x in r[r.exposure == src].iterrows():
                    rows.append(dict(outcome=outcome, timing=timing, exposure=key, cluster=x.cluster, group=x.group,
                                     estimate=x.estimate_per_10k, ci_low=x.ci_low, ci_high=x.ci_high, p=x.p,
                                     baseline=x.baseline_per_10k, unit="per 10,000 mother-days", n=None))
    res = pd.DataFrame(rows)
    # differences carry no baseline of their own; express them against the Medicaid baseline only for display
    base = res[res.group != "commercial_minus_medicaid"].set_index(["outcome", "timing", "exposure", "cluster", "group"]).baseline
    for c in ["estimate", "ci_low", "ci_high"]:
        res[f"{c}_pct"] = [100 * v / base.get((o, t, e, cl, g), float("nan")) if g != "commercial_minus_medicaid" else float("nan")
                           for v, o, t, e, cl, g in zip(res[c], res.outcome, res.timing, res.exposure, res.cluster, res.group)]
    res.to_csv(OUT / "ncc_results.csv", index=False)
    return res


def coefplot(res, exposure, relative, path, title_suffix):
    d = res[(res.exposure == exposure) & (res.cluster == "zip3") & (res.group != "commercial_minus_medicaid")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    ys = list(range(len(TIMINGS)))[::-1]
    for ax, (outcome, title) in zip(axes, OUTCOMES.items()):
        ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
        for y in ys:
            ax.axhline(y, color=GRID, lw=0.5, zorder=0)
        for dy, (payer, (label, color, marker)) in zip([0.13, -0.13], PAYERS.items()):
            for y, (timing, _) in zip(ys, TIMINGS):
                x = d[(d.outcome == outcome) & (d.timing == timing) & (d.group == payer)].iloc[0]
                est, lo, hi = (x.estimate_pct, x.ci_low_pct, x.ci_high_pct) if relative else (x.estimate, x.ci_low, x.ci_high)
                ax.plot([lo, hi], [y + dy] * 2, color=color, lw=2, solid_capstyle="round", zorder=2)
                ax.plot(est, y + dy, marker=marker, ms=6.5, color=color, mec="white", mew=1.2, zorder=3,
                        label=label if (y == ys[0] and outcome == "ed_visit") else None)
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        ax.set_xlabel(("Change relative to baseline (%) " if relative else "Change (absolute) ") + EXPOSURE_LABELS[exposure],
                      fontsize=7.5, color=MUTED)
        ax.tick_params(labelsize=7.5, colors=MUTED, length=0)
        for s in ["top", "right", "left"]:
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    labels = [SIXTY_DAY_LABELS[exposure] if t == "60day" else lab for t, lab in TIMINGS]
    axes[0].set_yticks(ys, labels, fontsize=8, color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path.with_suffix(".png"), dpi=300)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def sample_summary():
    d = pd.read_parquet(OUT / "individual_ed60.parquet")
    d["discharge"] = pd.to_datetime(d.discharge)
    d = d[d.discharge.dt.month.isin([5, 6, 7, 8]) & d.pay_type.isin(["COMMERCIAL", "MANAGED MEDICAID"])].copy()
    d["payer"] = d.pay_type.map({"COMMERCIAL": "Commercial", "MANAGED MEDICAID": "Medicaid"})
    race = d.race.fillna("UNKNOWN")
    d["race_eth"] = np.where(d.ethnicity == "HISPANIC", "Hispanic",
                             np.where(race == "UNKNOWN", "Unknown", "Non-Hispanic " + race.str.title()))
    cells = pd.read_parquet(OUT / "individual_day_ed_visit_cells.parquet", columns=["n", "dT"])
    w = cells.n.to_numpy(float)
    mean = np.average(cells.dT, weights=w)
    summary = dict(
        deliveries=int(len(d)), deliveries_by_payer=d.payer.value_counts().to_dict(),
        zip3=int(d.zip3.nunique()), mother_days=int(w.sum()),
        daily_dT_mean=float(mean), daily_dT_sd=float(np.sqrt(np.average((cells.dT - mean) ** 2, weights=w))),
        share_days_above_threshold=float(np.average(cells.dT > 0, weights=w)),
        mean_dT60_mean=float(d.mean_dT.mean()), mean_dT60_sd=float(d.mean_dT.std()),
        share_deliveries_any_hot_day=float((d.hot_days > 0).mean()))
    (OUT / "ncc_sample.json").write_text(json.dumps(summary, indent=2))
    rows = []
    for payer, g in d.groupby("payer"):
        rows.append(("Deliveries", payer, f"{len(g):,}"))
        rows.append(("Age, mean (SD), years", payer, f"{g.age.mean():.1f} ({g.age.std():.1f})"))
        for lab, share in g.race_eth.value_counts(normalize=True).sort_index().items():
            rows.append((f"Race and ethnicity: {lab}", payer, f"{100 * share:.1f}%"))
        rows.append(("Any ED visit, days 1–60", payer, f"{100 * g.any_ed60.mean():.1f}%"))
        rows.append(("Extreme-heat days in days 1–60, mean (SD)", payer, f"{g.hot_days.mean():.1f} ({g.hot_days.std():.1f})"))
        rows.append(("Mean ΔT over days 1–60, mean (SD), °C", payer, f"{g.mean_dT.mean():.1f} ({g.mean_dT.std():.1f})"))
    t = pd.DataFrame(rows, columns=["Characteristic", "payer", "value"]).pivot(
        index="Characteristic", columns="payer", values="value")
    t = t.reindex(list(dict.fromkeys(r[0] for r in rows)))
    t.to_csv(OUT / "ncc_table1.csv")
    print(json.dumps(summary, indent=2))


def main():
    sample_summary()
    res = collect()
    coefplot(res, "dT", True, OUT / "fig_ncc_main", "")
    coefplot(res, "dT", False, OUT / "fig_ncc_absolute", "")
    coefplot(res, "hot", True, OUT / "fig_ncc_alt_hot", "")
    coefplot(res, "above", True, OUT / "fig_ncc_alt_above", "")
    show = res[(res.cluster == "zip3") & (res.exposure == "dT")]
    print(show[["outcome", "timing", "group", "estimate", "ci_low", "ci_high", "p", "baseline", "estimate_pct"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
