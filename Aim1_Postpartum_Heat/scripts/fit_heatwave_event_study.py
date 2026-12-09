"""Matched heatwave event study: the grant's two-way matching, implemented on ZIP3 × date cells.

Heat is a ZIP3-day shock, so the matched comparison is made between places and dates, not between
individual mothers. Each heatwave onset in a ZIP3 is compared with two kinds of matched controls,
neither of which has a day above its own local Q95 anywhere in the event window:

  same place, other year   the same ZIP3 on the same calendar dates shifted by 364, 728 or 1,092 days
                           (keeps the day of week)
  same date, other place   up to 5 ZIP3s in the same Census division with a local Q95 within ±1.5 °C and a
                           mean Tmax over days −14 to −8 within ±1.5 °C of the event ZIP3's, closest
                           pre-onset temperature first

Event: first day of ≥ MIN_RUN consecutive days with Tmax above the local Q95, with no such day in the
PRE days before it. Window: event days −PRE … +POST. Cells carry the postpartum person-days at risk,
the observed encounter-days and the encounter-days expected from their days-since-discharge mix.

Primary model (stacked difference-in-differences, Poisson, SEs clustered by state of the event ZIP3):
    log E[encounter-days] = log(expected encounter-days) + Σ_k β_k · treated · 1[k]
                            + FE(stack × series) + FE(stack × event day)
Reference: days −14 to −8. Days −7 to −1 are leads; temperatures often climb toward the threshold
before onset, so they are reported but not used as reference. exp(β) is a rate ratio.
Pooled estimands: treated × {days 0–6, days 7–14} (leads −7 to −1 kept as their own term).
The same pooled model is also fitted as a person-day-weighted linear model on rates per 10,000
(absolute scale), and the Poisson pooled model with ZIP3 clustering as an inference sensitivity.
Controls: "place+date" (pooled, primary), "place" or "date".

Writes outputs/event_study_results.csv and outputs/event_study_summary.json.
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf

PROJECT = Path(__file__).resolve().parents[1]
WH_AHN = PROJECT.parent
OUT = PROJECT / "outputs"
ZIP3_DAILY = WH_AHN / "climate_zip3" / "tract_zip3_weights_032023"
XWALK = WH_AHN / "Crosswalks"
MIN_RUN = 2
PRE, POST = 14, 14
REF = (-14, -8)
SHIFTS = [-1092, -728, -364, 364, 728, 1092]
N_PLACE_CONTROLS = 5
Q95_CALIPER_C = 1.5
PRE_TMAX_CALIPER_C = 1.5
OUTCOMES = ["ed", "comp", "heat", "routine", "outpt", "comp_htn", "comp_inf"]
ARMS = {"place+date": ["place", "date"], "place": ["place"], "date": ["date"]}
# Census division by state FIPS
DIVISION = {s: d for d, states in {
    "New England": "09 23 25 33 44 50", "Middle Atlantic": "34 36 42",
    "East North Central": "17 18 26 39 55", "West North Central": "19 20 27 29 31 38 46",
    "South Atlantic": "10 11 12 13 24 37 45 51 54", "East South Central": "01 21 28 47",
    "West South Central": "05 22 40 48", "Mountain": "04 08 16 30 32 35 49 56",
    "Pacific": "06 41 53"}.items() for s in states.split()}


def zip3_geography():
    w = pd.read_csv(XWALK / "tract_zip3_weights_032023.csv", dtype={"zip3": str, "tract": str})
    c = pd.read_csv(XWALK / "census2020_tract_centroids.csv", dtype={"geoid": str}).rename(columns={"geoid": "tract"})
    w = w.merge(c, on="tract")
    w["state"] = w.tract.str[:2]
    geo = w.groupby("zip3").apply(lambda g: pd.Series({
        "lat": np.average(g.lat, weights=g.weight), "lon": np.average(g.lon, weights=g.weight),
        "state": g.groupby("state").weight.sum().idxmax()}), include_groups=False).reset_index()
    geo["division"] = geo.state.map(DIVISION)
    return geo


def climate_grids():
    """ZIP3 × date matrices of Tmax and of days above the local Q95, 2021–2024."""
    q95 = pd.read_csv(OUT / "zip3_thresholds.csv", dtype={"zip3": str})[["zip3", "q95"]]
    clim = pd.concat([pd.read_parquet(ZIP3_DAILY / f"prism_zip3_daily_{y}.parquet", columns=["zip3", "date", "tmax_c"])
                      for y in range(2021, 2025)])
    clim = clim.merge(q95, on="zip3")
    clim["date"] = pd.to_datetime(clim.date)
    tmax = clim.pivot(index="zip3", columns="date", values="tmax_c")
    hot = (tmax.gt(q95.set_index("zip3").q95.reindex(tmax.index), axis=0)) | tmax.isna()  # missing = not clean
    return tmax, hot, q95.set_index("zip3").q95


def find_events(hot):
    h = hot.to_numpy()
    n = h.shape[1]
    run = np.ones_like(h, dtype=bool)
    for j in range(1, MIN_RUN):
        run[:, :n - j] &= h[:, j:]
        run[:, n - j:] = False
    prior = np.zeros_like(h, dtype=bool)
    for j in range(1, PRE + 1):
        prior[:, j:] |= h[:, :-j]
    onset = h & run & ~prior
    onset[:, :PRE] = False
    onset[:, n - POST:] = False
    zi, ti = np.nonzero(onset)
    return pd.DataFrame({"zip3": hot.index[zi], "t0": hot.columns[ti]})


def build_stack(events, tmax, hot, q95, geo):
    dates = hot.columns
    idx = {d: i for i, d in enumerate(dates)}
    h, tm = hot.to_numpy(), tmax.to_numpy()
    zrow = {z: i for i, z in enumerate(hot.index)}
    clean = lambda z, t: (t - PRE >= 0) and (t + POST < len(dates)) and not h[zrow[z], t - PRE:t + POST + 1].any()
    pre_tmax = lambda z, t: np.nanmean(tm[zrow[z], t + REF[0]:t + REF[1] + 1])
    geo = geo.set_index("zip3")
    rows = []
    for e, ev in enumerate(events.itertuples(index=False)):
        t = idx[ev.t0]
        if ev.zip3 not in geo.index:
            continue
        g = geo.loc[ev.zip3]
        pt = pre_tmax(ev.zip3, t)
        rows.append((e, ev.zip3, g.state, ev.zip3, t, 1, "treated", pt))
        for s in SHIFTS:
            if 0 <= t + s < len(dates) and clean(ev.zip3, t + s):
                rows.append((e, ev.zip3, g.state, ev.zip3, t + s, 0, "place", pre_tmax(ev.zip3, t + s)))
        cand = geo[(geo.division == g.division) & (geo.index != ev.zip3) & geo.index.isin(list(zrow))]
        cand = cand[(q95.reindex(cand.index) - q95[ev.zip3]).abs() <= Q95_CALIPER_C]
        cand = cand.loc[np.array([clean(z2, t) for z2 in cand.index], dtype=bool)]
        if len(cand):
            cand = cand.assign(pre=[pre_tmax(z2, t) for z2 in cand.index])
            cand = cand.assign(gap=(cand.pre - pt).abs())
            cand = cand[cand.gap <= PRE_TMAX_CALIPER_C].sort_values("gap").head(N_PLACE_CONTROLS)
            rows += [(e, ev.zip3, g.state, z2, t, 0, "date", c.pre) for z2, c in cand.iterrows()]
    units = pd.DataFrame(rows, columns=["event", "event_zip3", "event_state", "zip3", "t_anchor", "treated", "arm",
                                        "pre_tmax"])
    k = np.arange(-PRE, POST + 1)
    stack = units.loc[units.index.repeat(len(k))].reset_index(drop=True)
    stack["k"] = np.tile(k, len(units))
    stack["date"] = dates[stack.t_anchor + stack.k]
    return units, stack


def prepare(stack, outcome, arms):
    d = stack[stack.arm.isin(["treated", *arms])]
    keep = d.groupby("event").treated.transform(lambda s: (s == 0).any())
    d = d[keep & (d.person_days > 0) & (d[f"x_{outcome}"] > 1e-9)].copy()
    d["y"] = d[f"y_{outcome}"]
    d["log_expected"] = np.log(d[f"x_{outcome}"])
    d["rate"] = 1e4 * d.y / d.person_days
    d["expected"] = 1e4 * d[f"x_{outcome}"] / d.person_days
    d["series"] = d.event.astype(str) + "_" + d.zip3 + "_" + d.t_anchor.astype(str)
    d["event_k"] = d.event.astype(str) + "_" + d.k.astype(str)
    d["lead"] = (d.treated * d.k.between(-7, -1)).astype(float)
    d["post_0_6"] = (d.treated * d.k.between(0, 6)).astype(float)
    d["post_7_14"] = (d.treated * d.k.between(7, POST)).astype(float)
    return d


def result(term, est, se, scale, base, d, **extra):
    r = dict(term=term, estimate=est, se=se, ci_low=est - 1.96 * se, ci_high=est + 1.96 * se, scale=scale,
             baseline_per_10k=base, n_events=d.event.nunique(), n_series=d.series.nunique(), n_cells=len(d),
             person_days=int(d.person_days.sum()), **extra)
    if scale == "log_rr":
        r.update(rr=np.exp(est), rr_low=np.exp(est - 1.96 * se), rr_high=np.exp(est + 1.96 * se))
        r.update(pct=100 * (r["rr"] - 1), pct_low=100 * (r["rr_low"] - 1), pct_high=100 * (r["rr_high"] - 1),
                 excess_per_10k=base * (r["rr"] - 1))
    else:
        r.update(pct=100 * est / base, pct_low=100 * r["ci_low"] / base, pct_high=100 * r["ci_high"] / base,
                 excess_per_10k=est)
    return r


def fit(stack, outcome, label, arms, event_time):
    d = prepare(stack, outcome, arms)
    ref = d[(d.treated == 1) & d.k.between(*REF)]
    base = 1e4 * ref.y.sum() / ref.person_days.sum()
    out = []
    tag = dict(outcome=outcome, controls=label)
    pooled = "lead + post_0_6 + post_7_14"
    m = pf.fepois(f"y ~ {pooled} | series + event_k", data=d, offset="log_expected", vcov={"CRV1": "event_state"})
    out += [result(t, m.coef()[t], m.se()[t], "log_rr", base, d, model="poisson", cluster="state", **tag)
            for t in ["lead", "post_0_6", "post_7_14"]]
    m = pf.fepois(f"y ~ {pooled} | series + event_k", data=d, offset="log_expected", vcov={"CRV1": "event_zip3"})
    out += [result(t, m.coef()[t], m.se()[t], "log_rr", base, d, model="poisson", cluster="zip3", **tag)
            for t in ["lead", "post_0_6", "post_7_14"]]
    m = pf.feols(f"rate ~ {pooled} + expected | series + event_k", data=d, weights="person_days",
                 vcov={"CRV1": "event_state"})
    out += [result(t, m.coef()[t], m.se()[t], "per_10k", base, d, model="linear", cluster="state", **tag)
            for t in ["lead", "post_0_6", "post_7_14"]]
    if event_time:
        ks = [k for k in range(-PRE, POST + 1) if not REF[0] <= k <= REF[1]]
        for k in ks:
            d[f"tk_{k + PRE}"] = (d.treated * (d.k == k)).astype(float)
        terms = [f"tk_{k + PRE}" for k in ks]
        m = pf.fepois(f"y ~ {' + '.join(terms)} | series + event_k", data=d, offset="log_expected",
                      vcov={"CRV1": "event_state"})
        out += [result(f"k{k}", m.coef()[t], m.se()[t], "log_rr", base, d, model="poisson", cluster="state", **tag)
                for k, t in zip(ks, terms)]
    return out


def main():
    warnings.filterwarnings("ignore")
    t0 = time.time()
    tmax, hot, q95 = climate_grids()
    geo = zip3_geography()
    events = find_events(hot)
    print(f"{len(events):,} heatwave onsets in {events.zip3.nunique()} ZIP3s ({time.time() - t0:.0f}s)", flush=True)
    units, stack = build_stack(events, tmax, hot, q95, geo)
    panel = pd.read_parquet(PROJECT / "outputs" / "panel" / "panel_overall.parquet",
                            columns=["zip3", "date", "person_days", *[f"{p}_{o}" for o in OUTCOMES for p in "yx"]])
    panel["zip3"] = panel.zip3.astype(str)
    stack = stack.merge(panel, on=["zip3", "date"], how="left").fillna({"person_days": 0})
    arm_counts = units.groupby("arm").size().to_dict()
    tr = units[units.arm == "treated"].set_index("event").pre_tmax
    balance = {arm: float((units[units.arm == arm].set_index("event").pre_tmax - tr).abs().mean())
               for arm in ["place", "date"]}
    print(f"stack: {len(stack):,} cells; series by arm {arm_counts}; mean |pre-onset Tmax gap| {balance} "
          f"({time.time() - t0:.0f}s)", flush=True)

    results = []
    for outcome in OUTCOMES:
        for label, arms in ARMS.items():
            results += fit(stack, outcome, label, arms, event_time=(label == "place+date"))
        print(f"{outcome} done ({time.time() - t0:.0f}s)", flush=True)
    res = pd.DataFrame(results)
    res.to_csv(OUT / "event_study_results.csv", index=False)
    summary = dict(min_run=MIN_RUN, pre=PRE, post=POST, reference_days=REF, events=len(events),
                   events_matched=int(units[units.arm == "treated"].event.nunique()),
                   event_zip3s=int(events.zip3.nunique()),
                   events_by_year=events.t0.dt.year.value_counts().sort_index().to_dict(),
                   series_by_arm=arm_counts, mean_abs_pre_tmax_gap_c=balance, q95_caliper_c=Q95_CALIPER_C,
                   pre_tmax_caliper_c=PRE_TMAX_CALIPER_C, n_place_controls=N_PLACE_CONTROLS)
    (OUT / "event_study_summary.json").write_text(json.dumps(summary, indent=2, default=int))
    pooled = res[(res.model == "poisson") & (res.cluster == "state") & ~res.term.str.match(r"k-?\d+")]
    print(pooled[["outcome", "controls", "term", "pct", "pct_low", "pct_high", "excess_per_10k", "n_events"]]
          .round(2).to_string(index=False))
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
