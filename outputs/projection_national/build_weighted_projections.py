"""Standardize the manuscript's fixed-threshold postpartum projection to natality margins.

Run with the project Python 3.12 installation. The public margins targets.csv and
age_targets.csv in this directory are produced by build_birth_targets.py. Results go
to Aim1_Postpartum_Heat/outputs/projection_national/.
"""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROJECT = ROOT / "Aim1_Postpartum_Heat"
sys.path.insert(0, str(PROJECT / "scripts"))
from build_projections_annual import (CLIMATE_CACHE, MONTHS, locate_grid_cells, prepare_cohort,
                                      source_runs, catalog, load_q, HISTORICAL)

OUT = PROJECT / "outputs"
RESULTS = OUT / "projection_national"
PAYERS = ("commercial", "medicaid")
METRICS = ("hot_days", "mean_dT")
STRATA = ["state", "month", "payer"]
YEARS = np.arange(2026, 2101)
PRISM_PERIOD = "2041-2060"


def deliveries():
    d = pd.read_parquet(OUT / "individual_ed60.parquet", columns=[
        "delivery_id", "state", "zip3", "discharge", "n_days", "pay_type", "any_ed60", "age",
        "hot_days", "mean_dT",
    ])
    d["month"] = d.discharge.dt.month
    d["payer"] = d.pay_type.map({"COMMERCIAL": "commercial", "MANAGED MEDICAID": "medicaid"})
    d = d[d.discharge.dt.year.between(2021, 2024) & d.month.between(5, 8)
          & d.payer.notna() & d.n_days.eq(60)].copy()
    assert d.delivery_id.is_unique and len(d) == 1233044 and d.state.nunique() == 49
    sys.path.append(str(ROOT / "analysis_heat" / "deps"))
    import duckdb
    with duckdb.connect(str(PROJECT / "data" / "aim1.duckdb"), read_only=True) as con:
        ids = con.execute("SELECT DISTINCT delivery_id FROM outcome_events "
                          "WHERE outcome='complication' AND day BETWEEN 1 AND 60").df().delivery_id
    d["any_comp60"] = d.delivery_id.isin(ids).astype(int)
    return d


def climate_inputs(cohort, zip3s, zi):
    lat, lon, levels, cell_i, cell_j = locate_grid_cells(zip3s)
    rank = np.clip(cohort.tau.to_numpy(), levels[0], levels[-1])
    lo = np.clip(np.searchsorted(levels, rank, side="right") - 1, 0, len(levels) - 2)
    frac = (rank - levels[lo]) / (levels[lo + 1] - levels[lo])
    ix = np.ravel_multi_index((cohort.month.to_numpy() - 5, lo, zi), (6, len(levels), len(zip3s)))
    return dict(ix=ix, upper=ix+len(zip3s), frac=frac, complement=1-frac, cell_i=cell_i,
                cell_j=cell_j, lat=lat, lon=lon, levels=levels,
                dT=cohort.dT.to_numpy(), zip3s=zip3s)


def grid_quantiles(path, c):
    grid, lat, lon, levels = load_q(path)
    for a, b in [(lat, c["lat"]), (lon, c["lon"]), (levels, c["levels"])]:
        np.testing.assert_array_equal(a, b)
    return grid[MONTHS - 1][:, :, c["cell_i"], c["cell_j"]]


def daily_temperatures(delta, c):
    flat = delta.ravel()
    return c["dT"] + (flat[c["ix"]] * c["complement"] + flat[c["upper"]] * c["frac"])


def calibrate(strata, path):
    """Verify one-to-one sample support for every estimated geographic target."""
    target = pd.read_csv(path)
    assert set(target.payer.unique()) == set(PAYERS) and not target.duplicated(STRATA).any()
    assert np.isfinite(target.target_deliveries).all() and target.target_deliveries.gt(0).all()
    augmented = strata.merge(target[STRATA + ["target_deliveries"]], on=STRATA, how="outer",
                             validate="one_to_one", sort=False, indicator=True)
    if augmented._merge.ne("both").any():
        raise ValueError("Population and sample support differ: " +
                         augmented.loc[augmented._merge.ne("both"),STRATA+["_merge"]].to_string(index=False))
    augmented = augmented.drop(columns="_merge")
    pd.testing.assert_frame_equal(augmented[STRATA], strata[STRATA])
    return augmented


def rake_age(d, geographical, path):
    """Fit both margins on populated cells, then attach a final weight to every delivery."""
    age_keys = ["month","payer","age_group"]
    d = d.assign(age_group=pd.cut(d.age,[-np.inf,19,24,29,34,39,np.inf],
        labels=["<20","20-24","25-29","30-34","35-39","40+"]).astype(str))
    assert d.age.notna().all()
    cells = (d.groupby(STRATA+["age_group"], as_index=False)
             .agg(n=("age","size"),ed_visit=("any_ed60","sum"),complication=("any_comp60","sum")))
    cells = cells.merge(geographical[STRATA+["target_deliveries"]],on=STRATA,validate="many_to_one")
    age = pd.read_csv(path).rename(columns={"target_deliveries":"age_target"})
    assert not age.duplicated(age_keys).any() and age.age_target.gt(0).all()
    assert set(map(tuple,cells[age_keys].drop_duplicates().values))==set(map(tuple,age[age_keys].values))
    cells = cells.merge(age,on=age_keys,validate="many_to_one")
    geo_targets=geographical.groupby(["month","payer"]).target_deliveries.sum()
    age_targets=age.groupby(["month","payer"]).age_target.sum()
    np.testing.assert_allclose(geo_targets.sort_index(),age_targets.sort_index(),atol=1e-6,rtol=1e-10)
    cells["mass"]=cells.n.astype(float)
    for iteration in range(1,1001):
        for keys,field in [(STRATA,"target_deliveries"),(age_keys,"age_target")]:
            cells["mass"] *= cells[field]/cells.groupby(keys).mass.transform("sum")
        error=max((cells.groupby(keys).mass.transform("sum")/cells[field]-1).abs().max()
                  for keys,field in [(STRATA,"target_deliveries"),(age_keys,"age_target")])
        if error<1e-10:
            break
    else:
        raise ValueError("Age/state calibration did not converge")
    cells["weight"]=cells.mass/cells.n
    assert np.isfinite(cells.weight).all() and cells.weight.gt(0).all()
    for outcome in ["ed_visit","complication"]:
        cells[f"weighted_{outcome}"]=cells[outcome]*cells.weight
    weighted=d.merge(cells[STRATA+["age_group","weight"]], on=STRATA+["age_group"],
                     how="left",validate="many_to_one")
    assert len(weighted)==len(d) and weighted.weight.notna().all()
    cells=cells.drop(columns="target_deliveries").rename(columns={"mass":"target_deliveries"})
    return weighted, cells, dict(rake_iterations=iteration,max_relative_margin_residual=float(error))


def daily_weights(d, cohort, zip3s):
    """Accumulate episode weights on days 1–60 at each residential ZIP3."""
    origin=d.discharge.min()
    width=(cohort.date.max()-origin).days+2
    zi=pd.Index(zip3s).get_indexer(cohort.zip3)
    dt=(cohort.date-origin).dt.days.to_numpy()
    weights=[]
    for payer in PAYERS:
        g=d[d.payer.eq(payer)]
        changes=np.zeros((len(zip3s),width),dtype=np.float64)
        z=pd.Index(zip3s).get_indexer(g.zip3)
        t=(g.discharge-origin).dt.days.to_numpy()
        np.add.at(changes,(z,t+1),g.weight.to_numpy())
        np.add.at(changes,(z,t+61),-g.weight.to_numpy())
        counts=changes.cumsum(axis=1)[zi,dt]
        assert counts.min()>-1e-7
        counts=np.maximum(counts,0.)
        np.testing.assert_allclose(counts.sum(),60*g.weight.sum(),atol=1e-5,rtol=1e-12)
        np.testing.assert_allclose(np.dot(counts,cohort.dT)/counts.sum(),np.average(g.mean_dT,weights=g.weight),atol=1e-9)
        np.testing.assert_allclose(np.dot(counts,(cohort.dT>0).astype(float))*60/counts.sum(),
                                   np.average(g.hot_days,weights=g.weight),atol=1e-9)
        weights.append(counts)
    return np.array(weights)


def raked_exposure(c, final_weights, cohort, runs, scenarios, workers):
    """Project the calibrated and original cohorts side by side on identical daily temperatures."""
    original = pd.read_csv(OUT/"projection_annual"/"exposure_by_model.csv")
    original = original.set_index(["scenario","model","payer","year"],verify_integrity=True).sort_index()
    raw = cohort.loc[:,list(PAYERS)].to_numpy(float).T
    totals = np.stack([final_weights.sum(axis=1),raw.sum(axis=1)])
    weights = np.concatenate([final_weights,raw])
    weights = np.ascontiguousarray(weights / weights.sum(axis=1,keepdims=True))
    def means(temp):
        h = 60*np.einsum("ij,j->i",weights,(temp>0).astype(float),optimize=False)
        m = np.einsum("ij,j->i",weights,temp,optimize=False)
        group = np.stack([h,m],axis=1).reshape(2,2,2)
        pooled = np.einsum("ij,ijk->ik",totals/totals.sum(axis=1,keepdims=True),group)
        return np.concatenate([group,pooled[:,None,:]],axis=1)
    observed = pd.DataFrame(means(c["dT"])[0],index=[*PAYERS,"all"],columns=METRICS).rename_axis("payer")
    original0 = pd.read_csv(OUT/"projection"/"exposure.csv").query("scenario=='observed'").set_index("payer")
    np.testing.assert_allclose(means(c["dT"])[1],original0.loc[[*PAYERS,"all"],list(METRICS)],atol=1e-9,rtol=0)
    observed.to_csv(RESULTS/"observed_exposure.csv")
    def compute(task):
        scenario,model=task
        hist=grid_quantiles(runs[model][HISTORICAL],c)
        result=np.empty((len(YEARS),2,3,2))
        for i,year in enumerate(YEARS):
            path=CLIMATE_CACHE/scenario/model/f"{year}.npz"
            with np.load(BytesIO(path.read_bytes())) as v:
                assert (v["scenario"].item(),v["model"].item(),v["year"].item())==(scenario,model,year)
                np.testing.assert_array_equal(v["zip3"],c["zip3s"])
                np.testing.assert_array_equal(v["months"],MONTHS)
                np.testing.assert_array_equal(v["quantile_levels"],c["levels"])
                n=v["n_days"]
                assert np.array_equal(n,[31,30,31,31,30,31]) or np.all(n==30)
                delta=v["tmax_quantiles"]-hist
            assert np.isfinite(delta).all()
            result[i]=means(daily_temperatures(delta,c))
        frames=[]
        for j,p in enumerate([*PAYERS,"all"]):
            np.testing.assert_allclose(result[:,1,j],original.loc[(scenario,model,p),list(METRICS)],rtol=0,atol=1e-9)
            f=pd.DataFrame(result[:,0,j],columns=METRICS)
            frames.append(f.assign(scenario=scenario,model=model,year=YEARS,payer=p))
        print(f"Calibrated and independently replicated: {scenario} {model}",flush=True)
        return pd.concat(frames,ignore_index=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        frames=list(pool.map(compute,[(s,m) for s,models in scenarios.items() for m in models]))
    exposure=pd.concat(frames,ignore_index=True)
    groups=exposure.groupby(["scenario","year","payer"],sort=True)
    summ=[groups.size().rename("climate_models")]
    for metric in METRICS:
        for name,q in [("median",.5),("p10",.1),("p90",.9)]:
            summ.append(groups[metric].quantile(q).rename(f"{metric}_{name}"))
    pd.concat(summ,axis=1).to_csv(RESULTS/"exposure_summary.csv")
    exposure.to_csv(RESULTS/"exposure_by_model.csv", index=False)
    return exposure,observed


def project(exposure, observed, strata):
    """Compute pointwise annual changes and trajectory-wise cumulative event counts."""
    coefficients = pd.read_csv(OUT/"ncc_results.csv").query(
        "timing == '60day' and exposure == 'dT' and cluster == 'zip3'").set_index(["outcome","group"])
    groups = strata.groupby("payer")
    volume = groups.target_deliveries.sum()
    rng = np.random.default_rng(20261130)
    # Integrate over every climate model with equal probability. Share coefficient draws
    # across models, pathways, and years, pairing payer slopes through fitted covariance.
    n_coef = 4000
    acute, cumulative, risks, correlations = [], [], {}, {}
    for outcome in ["ed_visit","complication"]:
        coef = coefficients.loc[outcome]
        fit = coef.loc[list(PAYERS),"estimate"].to_numpy()
        se = (coef.ci_high-coef.ci_low)/(2*1.96)
        cov = (se.commercial**2 + se.medicaid**2 - se.commercial_minus_medicaid**2) / 2.
        covariance = np.array([[se.commercial**2,cov],[cov,se.medicaid**2]])
        assert np.linalg.eigvalsh(covariance).min() > 0
        np.testing.assert_allclose(np.array([1,-1]) @ covariance @ np.array([1,-1]),se.commercial_minus_medicaid**2)
        correlations[outcome] = cov/(se.commercial*se.medicaid)
        centered = rng.multivariate_normal(np.zeros(2), covariance, size=n_coef//2)
        beta = fit + np.concatenate([centered,-centered])
        risk = groups[f"weighted_{outcome}"].sum() / volume
        risks[outcome] = risk.to_dict()
        for scenario, e in exposure.groupby("scenario"):
            changes = {}
            for p in PAYERS:
                mat = e[e.payer.eq(p)].pivot(index="year",columns="model",values="mean_dT").sort_index(axis=1)
                np.testing.assert_array_equal(mat.index,YEARS)
                changes[p] = mat.to_numpy() - observed.loc[p,"mean_dT"]
            pooled = {}
            for kind, payer, slopes in [
                ("estimated","commercial",beta[:,0]),
                ("estimated","medicaid",beta[:,1]),
                ("potential_need","medicaid",beta[:,0] * risk.medicaid/risk.commercial),
            ]:
                delta = changes[payer]
                if payer=="medicaid":
                    # The same model and coefficient pair applies to every year of each trajectory.
                    pooled[kind] = delta[YEARS<=2075].sum(axis=0)[:,None] * slopes * (volume[payer]/100.)
                for ix,year in enumerate(YEARS):
                    draw = delta[ix,:,None] * slopes * 1000.
                    lo,center,hi = np.quantile(draw,[.025,.50,.975])
                    acute.append(dict(outcome=outcome,scenario=scenario,year=year,payer=payer,kind=kind,
                                      climate_models=delta.shape[1],baseline_per100k=risk[payer]*1e5,
                                      exposure_change=np.median(delta[ix]),per100k=center,per100k_low=lo,per100k_high=hi,
                                      count=center*volume[payer]/1e5,count_low=lo*volume[payer]/1e5,
                                      count_high=hi*volume[payer]/1e5))
            gap = pooled["potential_need"]-pooled["estimated"]
            for kind, draw in [*pooled.items(),("gap",gap)]:
                lo,center,hi = np.quantile(draw,[.025,.50,.975])
                # Preserve the manuscript's point-estimate convention for the scenario gap.
                if kind=="gap":
                    center = np.median(pooled["potential_need"])-np.median(pooled["estimated"])
                cumulative.append(dict(outcome=outcome,scenario=scenario,kind=kind,start_year=2026,end_year=2075,
                                       annual_deliveries=volume.medicaid,count=center,count_low=lo,count_high=hi,
                                       paired_draw_median=np.median(draw)))
    pd.DataFrame(acute).to_csv(RESULTS/"acute_care.csv",index=False)
    pd.DataFrame(cumulative).to_csv(RESULTS/"cumulative.csv",index=False)
    return dict(weighted_baseline_risks=risks,coefficient_correlations=correlations,
                coefficient_draws_per_model=n_coef,
                climate_uncertainty="Every model with equal weight, each crossed with all coefficient draws.")


def weighted_map(c, weights, runs, scenarios, zi, workers):
    """Recalibrate the payer and discharge-day mix within each mapped ZIP3."""
    totals = np.bincount(zi,weights=weights,minlength=len(c["zip3s"]))
    def avg(hot):
        return 60*np.bincount(zi,weights=weights*hot,minlength=len(totals))/totals
    def one(model):
        delta = (grid_quantiles(runs[model][("ssp245", PRISM_PERIOD)],c) -
                 grid_quantiles(runs[model][HISTORICAL],c))
        return avg(daily_temperatures(delta,c)>0)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        projections = list(pool.map(one,scenarios["ssp245"]))
    result = pd.DataFrame(dict(zip3=c["zip3s"],scenario="ssp245",period=PRISM_PERIOD,
                               hot_days_obs=avg(c["dT"]>0),
                               hot_days_future=np.median(projections,axis=0),mother_days=totals))
    assert np.isfinite(result[["hot_days_obs","hot_days_future"]]).all().all()
    result.to_csv(RESULTS/"zip3_map.csv",index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target",type=Path,default=HERE/"targets.csv")
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    RESULTS.mkdir(parents=True,exist_ok=True)
    d = deliveries()
    print("Prepared original eligible deliveries",flush=True)
    cohort = prepare_cohort()
    zip3s=sorted(cohort.zip3.unique())
    zi=pd.Index(zip3s).get_indexer(cohort.zip3)
    c = climate_inputs(cohort,zip3s,zi)
    runs,_ = catalog()
    scenarios = source_runs(runs)
    counts=(d.groupby(STRATA,as_index=False).agg(n=("age","size"),ed_visit=("any_ed60","sum"),
                                                 complication=("any_comp60","sum")))
    geographical=calibrate(counts,args.target)
    d,cells,rake_audit=rake_age(d,geographical,args.target.with_name("age_targets.csv"))
    weights=daily_weights(d,cohort,zip3s)
    print("Raked weights and matched delivery-level heat to mother-day exposures",rake_audit,flush=True)
    weighted_map(c,weights.sum(axis=0),runs,scenarios,zi,args.workers)
    exposure,observed=raked_exposure(c,weights,cohort,runs,scenarios,args.workers)
    details=project(exposure,observed,cells)
    audit={}
    for p,g in cells.groupby("payer"):
        w=g.weight
        state_month=geographical[geographical.payer.eq(p)]
        audit[p]=dict(sample_deliveries=int(g.n.sum()),annual_target=float(g.target_deliveries.sum()),
                      min_4year_expansion_weight=float(w.min()),max_4year_expansion_weight=float(w.max()),
                      effective_sample_size=float((w*g.n).sum()**2/(g.n*w**2).sum()),
                      min_state_month_size=int(state_month.n.min()),
                      state_month_cells_below_10=int((state_month.n<10).sum()),
                      states=int(g.state.nunique()))
    (RESULTS/"weighting_audit.json").write_text(json.dumps(dict(
        population_inputs=[str(args.target.relative_to(ROOT)),str(args.target.with_name("age_targets.csv").relative_to(ROOT))],
        population_sources="outputs/projection_national/population_sources.md",
        analysis_script=str(Path(__file__).resolve().relative_to(ROOT)),
        clinical_slopes="Original payer-specific absolute 60-day claims coefficients, without weighted refitting.",
        simulated_rates="Commercial slope is multiplied by the ratio of Medicaid to commercial baseline risks under the calibrated weights.",
        calibration="Iterative proportional fitting to estimated state/month/payer delivery counts and month/payer maternal-age margins; 2021–24 pooled claims, mean annual target.",
        volume_assumption="2021–24 average annual May–August volume in the 48 contiguous states and DC held constant through 2100.",
        coefficient_draws="Two thousand joint normal draws of centered payer slopes, augmented by their sign-reversed pairs; fixed random seed 20261130. Draws shared across models, pathways and years.",
        gap="Benchmark median minus claims median; interval from paired draw-by-draw differences.",
        omitted_uncertainty="Population margins, calibrated baselines, transportability, utilization changes and birth-volume changes are treated as fixed in the intervals.",
        payers=audit,years=YEARS.tolist(),**rake_audit,
        climate_models={s:len(m) for s,m in scenarios.items()},**details,
        verification="All 4,425 annual model projections reproduce original unweighted payer and combined heat outcomes within 1e-9; complete 60-day exposure for every episode."),indent=2))
    print(json.dumps(audit,indent=2),flush=True)


if __name__=="__main__":
    main()
