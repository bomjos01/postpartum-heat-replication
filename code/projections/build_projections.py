"""Postpartum heat exposure and acute care under future warming (NEX-GDDP-CMIP6, quantile delta mapping).

Climate. For every observed postpartum day in the analytic sample (ZIP3 × date, deliveries discharged May–August
2021–2024, days 1–60 after discharge), observed PRISM Tmax is shifted by the change projected by each CMIP6 model at
the same quantile of the same calendar month:
    Tmax_future = Tmax_obs + [Q_future,m(τ) − Q_hist,m(τ)],   τ = rank of Tmax_obs in the ZIP3's PRISM month-m
                                                              distribution, 1995–2014 (clipped to 0.005–0.995)
Q are monthly quantiles of daily tasmax at the 0.25° grid cell nearest the ZIP3's housing-weighted centroid, from
historical (1995–2014) and SSP2-4.5 / SSP5-8.5 runs (2041–2060, 2081–2100); linear interpolation between the 25
stored quantile levels. ΔT is computed against the fixed 1988–2017 ZIP3 thresholds (no adaptation) and, as a
sensitivity analysis, against thresholds shifted by each model's projected change in the May–September 95th
percentile (full adaptation of the threshold). Births, their timing and place, and baseline rates are held at 2021–2024.

Exposure, per delivery (60-day window): extreme-heat days (ΔT > 0), mean ΔT and degree-days above the threshold, by
payer, each the mother-day-weighted mean over the sample × 60.

Acute care. The 60-day delivery-level models (ZIP3 + year FE, by payer) are linear, so the projected change in the
probability of any ED visit (or complication) in 60 days is β × change in exposure:
    main         β per 1 °C of mean ΔT × change in mean ΔT
    sensitivity  β per degree-day above the threshold × change in degree-days (only heat above the threshold counts)
Reported per 100,000 deliveries and relative to the payer's baseline. "Potential need" applies the commercial
relative effect (% of baseline per °C) to Medicaid mothers' baseline: the increase that would be expected if their
need responded to heat as commercial mothers' does.
Uncertainty: 4,000 draws, each a random climate model and a coefficient draw from N(estimate, SE); medians and
2.5–97.5 percentiles. Climate models weighted equally (one run each; GFDL-CM4 gr2 duplicate dropped).

Writes outputs/projections/period/{zip3_delta_summary,exposure,acute_care,zip3_map}.csv and outputs/projection_summary.json.
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "outputs"
POUT = OUT / "projections" / "period"
CMIP = PROJECT / "outputs" / "climate_models" / "nex_gddp_cmip6"
ZIP3_DAILY = PROJECT / "outputs" / "weather" / "tract_zip3_weights_032023"
XWALK = PROJECT / "data" / "geography"
SCENARIOS = [("ssp245", "2041-2060"), ("ssp245", "2081-2100"), ("ssp585", "2041-2060"), ("ssp585", "2081-2100")]
MONTHS = np.arange(5, 11)            # postpartum days fall in May–October
WARM = np.arange(5, 10)              # threshold months (May–September)
N_DRAWS = 4000
DROP_MODELS = {"GFDL-CM4_gr2"}
FILE_RE = re.compile(r"^(.+)_(historical|ssp245|ssp585)_(r\d+i\d+p\d+f\d+)_(\d{4}-\d{4})\.npz$")


def log(msg, t0):
    print(f"{time.strftime('%H:%M:%S')} {msg} ({time.time() - t0:.0f}s)", flush=True)


def zip3_centroids():
    w = pd.read_csv(XWALK / "tract_zip3_weights_032023.csv", dtype={"zip3": str, "tract": str})
    c = pd.read_csv(XWALK / "census2020_tract_centroids.csv", dtype={"geoid": str})
    m = w.merge(c, left_on="tract", right_on="geoid")
    g = m.assign(wlat=m.lat * m.weight, wlon=m.lon * m.weight).groupby("zip3")[["wlat", "wlon", "weight"]].sum()
    return pd.DataFrame({"lat": g.wlat / g.weight, "lon": g.wlon / g.weight})


def catalog():
    runs = {}
    for f in CMIP.glob("*.npz"):
        m = FILE_RE.match(f.name)
        if m and m.group(1) not in DROP_MODELS:
            runs.setdefault(m.group(1), {})[(m.group(2), m.group(4))] = f
    need = [("historical", "1995-2014")] + SCENARIOS
    return {k: v for k, v in runs.items() if ("historical", "1995-2014") in v}, need


def load_q(path):
    z = np.load(path)
    q = z["tmax_quantiles"].astype(np.float32)
    q[z["tmax_quantiles"] == z["fill"]] = np.nan
    return q / float(z["scale"]), z["lat"], z["lon"], z["quantile_levels"]


def main():
    t0 = time.time()
    POUT.mkdir(parents=True, exist_ok=True)

    # ---- postpartum mother-day weights by ZIP3 × date × payer -------------------------------------------------
    cells = pd.read_parquet(OUT / "individual_day_ed_visit_cells.parquet", columns=["zip3", "date", "payer", "n"])
    w = cells.groupby(["zip3", "date", "payer"], as_index=False).n.sum()
    w = w.pivot_table(index=["zip3", "date"], columns="payer", values="n", fill_value=0).reset_index()
    w["date"] = pd.to_datetime(w.date)
    log(f"{len(w):,} ZIP3-days; mother-days {w[['commercial', 'medicaid']].sum().to_dict()}", t0)

    # ---- observed Tmax, thresholds and quantile rank τ in the 1995–2014 PRISM month distribution --------------
    q95 = pd.read_csv(OUT / "zip3_thresholds.csv", dtype={"zip3": str}).set_index("zip3").q95
    obs = pd.concat([pd.read_parquet(ZIP3_DAILY / f"prism_zip3_daily_{y}.parquet", columns=["zip3", "date", "tmax_c"])
                     for y in range(2021, 2025)])
    obs["date"] = pd.to_datetime(obs.date)
    w = w.merge(obs, on=["zip3", "date"])
    hist = pd.concat([pd.read_parquet(ZIP3_DAILY / f"prism_zip3_daily_{y}.parquet", columns=["zip3", "date", "tmax_c"])
                      for y in range(1995, 2015)])
    hist["month"] = pd.to_datetime(hist.date).dt.month
    hist = hist[hist.month.isin(MONTHS)]
    w["month"] = w.date.dt.month
    w = w.reset_index(drop=True)
    w["tau"] = np.nan
    refs = {k: np.sort(g.tmax_c.dropna().to_numpy()) for k, g in hist.groupby(["zip3", "month"])}
    for k, idx in w.groupby(["zip3", "month"]).groups.items():
        ref = refs.get(k)
        if ref is not None and len(ref):
            w.loc[idx, "tau"] = np.searchsorted(ref, w.loc[idx, "tmax_c"].to_numpy(), side="right") / len(ref)
    w = w.dropna(subset=["tau", "tmax_c"])
    w = w[w.zip3.isin(q95.index)]
    w["q95"] = w.zip3.map(q95)
    w["dT"] = w.tmax_c - w.q95
    log(f"τ assigned to {len(w):,} ZIP3-days; share τ ≥ 0.995: {(w.tau >= 0.995).mean():.3f}", t0)

    # ---- ZIP3 → nearest valid grid cell ---------------------------------------------------------------------
    runs, need = catalog()
    first = next(iter(runs.values()))[("historical", "1995-2014")]
    qh, lat, lon, levels = load_q(first)
    valid = np.isfinite(qh[MONTHS - 1]).all(axis=(0, 1))
    gl, gn = np.meshgrid(lat, lon - 360, indexing="ij")
    tree = cKDTree(np.c_[gl[valid], gn[valid] * np.cos(np.deg2rad(gl[valid]))])
    cen = zip3_centroids().reindex(sorted(w.zip3.unique()))
    _, k = tree.query(np.c_[cen.lat, cen.lon * np.cos(np.deg2rad(cen.lat))])
    vi, vj = np.where(valid)
    cell_i, cell_j = vi[k], vj[k]
    zip_index = {z: i for i, z in enumerate(cen.index)}
    zi = w.zip3.map(zip_index).to_numpy()
    mi = (w.month.to_numpy() - 1)
    tau = np.clip(w.tau.to_numpy(), levels[0], levels[-1])
    lo = np.clip(np.searchsorted(levels, tau, side="right") - 1, 0, len(levels) - 2)
    frac = (tau - levels[lo]) / (levels[lo + 1] - levels[lo])
    i95 = int(np.where(np.isclose(levels, 0.95))[0][0])

    wc, wm = w.commercial.to_numpy(float), w.medicaid.to_numpy(float)
    wall = wc + wm
    dT0 = w.dT.to_numpy()

    def exposure(dT):
        out = {}
        for p, wt in [("commercial", wc), ("medicaid", wm), ("all", wall)]:
            s = wt.sum()
            out[p] = dict(hot_days=60 * (wt * (dT > 0)).sum() / s, mean_dT=(wt * dT).sum() / s,
                          deg_days=60 * (wt * np.maximum(dT, 0)).sum() / s)
        return out

    rows = [dict(scenario="observed", period="2021-2024", model="PRISM", threshold="fixed", payer=p, **v)
            for p, v in exposure(dT0).items()]
    zrows, drows = [], []
    used = []
    for model, files in sorted(runs.items()):
        qh = load_q(files[("historical", "1995-2014")])[0][:, :, cell_i, cell_j]     # month × level × zip
        for scen, period in SCENARIOS:
            if (scen, period) not in files:
                continue
            qf = load_q(files[(scen, period)])[0][:, :, cell_i, cell_j]
            delta = qf - qh                                                           # month × level × zip
            d_day = delta[mi, lo, zi] * (1 - frac) + delta[mi, lo + 1, zi] * frac
            shift95 = np.nanmean(delta[WARM - 1, i95, :], axis=0)                     # per zip
            dT_fix = dT0 + d_day
            dT_adapt = dT_fix - shift95[zi]
            for thr, dT in [("fixed", dT_fix), ("adapted", dT_adapt)]:
                for p, v in exposure(dT).items():
                    rows.append(dict(scenario=scen, period=period, model=model, threshold=thr, payer=p, **v))
            hot0, hot1 = (dT0 > 0) * wall, (dT_fix > 0) * wall
            z = pd.DataFrame({"zi": zi, "w": wall, "h0": hot0, "h1": hot1}).groupby("zi").sum()
            zrows.append(pd.DataFrame({"zip3": cen.index[z.index], "scenario": scen, "period": period, "model": model,
                                       "hot_days_obs": 60 * z.h0 / z.w, "hot_days_future": 60 * z.h1 / z.w,
                                       "mother_days": z.w}))
            drows.append(dict(model=model, scenario=scen, period=period,
                              mean_shift_may_oct=float(np.average(d_day, weights=wall)),
                              mean_shift_q95=float(np.average(shift95[zi], weights=wall))))
        used.append(model)
        log(f"{model}", t0)
    expo = pd.DataFrame(rows)
    expo.to_csv(POUT / "exposure.csv", index=False)
    pd.DataFrame(drows).to_csv(POUT / "zip3_delta_summary.csv", index=False)
    zmap = pd.concat(zrows)
    zmap = zmap.groupby(["zip3", "scenario", "period"], as_index=False).agg(
        hot_days_obs=("hot_days_obs", "first"), hot_days_future=("hot_days_future", "median"),
        mother_days=("mother_days", "first"))
    zmap.to_csv(POUT / "zip3_map.csv", index=False)

    # ---- projected acute care --------------------------------------------------------------------------------
    res = pd.read_csv(OUT / "ncc_results.csv")
    res = res[(res.timing == "60day") & (res.cluster == "zip3")]
    rng = np.random.default_rng(20261110)
    base_expo = expo[expo.scenario == "observed"].set_index("payer")
    out = []
    for outcome in ["ed_visit", "complication"]:
        for exp_key, col in [("dT", "mean_dT"), ("above", "deg_days")]:
            coef = {}
            for p in ["commercial", "medicaid"]:
                r = res[(res.outcome == outcome) & (res.exposure == exp_key) & (res.group == p)].iloc[0]
                coef[p] = (r.estimate, (r.ci_high - r.ci_low) / (2 * 1.96), r.baseline)
            for thr in ["fixed", "adapted"]:
                for scen, period in SCENARIOS:
                    e = expo[(expo.scenario == scen) & (expo.period == period) & (expo.threshold == thr)]
                    for p in ["commercial", "medicaid"]:
                        chg = (e[e.payer == p].set_index("model")[col] - base_expo.loc[p, col]).to_numpy()
                        pick = rng.integers(0, len(chg), N_DRAWS)
                        b_own = rng.normal(coef[p][0], coef[p][1], N_DRAWS)
                        b_com = rng.normal(coef["commercial"][0], coef["commercial"][1], N_DRAWS)
                        base = coef[p][2]                       # % with any event in 60 days
                        draws = {"estimated": 1000 * b_own * chg[pick]}
                        if p == "medicaid":
                            draws["potential_need"] = 1000 * (b_com / coef["commercial"][2]) * base * chg[pick]
                        for kind, d in draws.items():
                            out.append(dict(outcome=outcome, exposure=exp_key, threshold=thr, scenario=scen,
                                            period=period, payer=p, kind=kind, baseline_per100k=1000 * base,
                                            exposure_change=float(np.median(chg)),
                                            per100k=float(np.median(d)), per100k_low=float(np.percentile(d, 2.5)),
                                            per100k_high=float(np.percentile(d, 97.5)),
                                            relative_pct=float(np.median(d) / (1000 * base) * 100),
                                            relative_low=float(np.percentile(d, 2.5) / (1000 * base) * 100),
                                            relative_high=float(np.percentile(d, 97.5) / (1000 * base) * 100)))
    acute = pd.DataFrame(out)
    acute.to_csv(POUT / "acute_care.csv", index=False)

    # ---- summary for the draft --------------------------------------------------------------------------------
    s = expo[expo.threshold == "fixed"].groupby(["scenario", "period", "payer"])
    summ = s[["hot_days", "mean_dT", "deg_days"]].agg(["median", lambda x: x.quantile(0.1), lambda x: x.quantile(0.9)])
    summ.columns = [f"{a}_{b}".replace("<lambda_0>", "p10").replace("<lambda_1>", "p90") for a, b in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(POUT / "exposure_summary.csv", index=False)
    births = (w.commercial.sum() + w.medicaid.sum()) / 60
    info = dict(models=len(used), model_names=used,
                runs_by_scenario={f"{a}_{b}": int(((expo.scenario == a) & (expo.period == b) & (expo.threshold == "fixed")
                                                   & (expo.payer == "all")).sum()) for a, b in SCENARIOS},
                zip3=int(w.zip3.nunique()), zip3_days=int(len(w)), deliveries_equiv=float(births),
                share_tau_top=float((w.tau >= 0.995).mean()))
    (OUT / "projection_summary.json").write_text(json.dumps(info, indent=2))
    pd.set_option("display.width", 250)
    print(summ.round(2).to_string(index=False))
    print(acute[(acute.threshold == "fixed")].round(1).to_string(index=False))
    log("done", t0)


if __name__ == "__main__":
    main()
