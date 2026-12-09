"""Estimate annual postpartum heat and acute care on the original cohort and model scale."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from build_projections import (
    MONTHS, N_DRAWS, OUT, POUT, ZIP3_DAILY, catalog, load_q, zip3_centroids,
)

OUTPUT = OUT / "projections" / "annual"
CLIMATE_CACHE = OUTPUT / "climate_quantiles"
PAYERS = ("commercial", "medicaid", "all")
OUTCOMES = ("ed_visit", "complication")
SCENARIOS = ("ssp245", "ssp585")
HISTORICAL = ("historical", "1995-2014")
METRICS = ("hot_days", "mean_dT", "deg_days")
GREGORIAN_WARM_MONTHS = np.array([31, 30, 31, 31, 30, 31])


def locate_grid_cells(zip3s):
    """Match ZIP3 centroids to the original valid NEX grid, in input order."""
    runs, _ = catalog()
    q, lat, lon, levels = load_q(next(iter(runs.values()))[HISTORICAL])
    valid = np.isfinite(q[MONTHS - 1]).all(axis=(0, 1))
    gl, gn = np.meshgrid(lat, lon - 360, indexing="ij")
    centroids = zip3_centroids().loc[list(zip3s), ["lat", "lon"]]
    tree = cKDTree(np.c_[gl[valid], gn[valid] * np.cos(np.deg2rad(gl[valid]))])
    _, indexes = tree.query(np.c_[centroids.lat, centroids.lon * np.cos(np.deg2rad(centroids.lat))])
    i, j = np.where(valid)
    return lat, lon, levels, i[indexes], j[indexes]


def prepare_cohort():
    """Apply the original dates, exposure threshold, PRISM ranks and cohort weights."""
    cells = pd.read_parquet(OUT / "individual_day_ed_visit_cells.parquet",
                            columns=["zip3", "date", "payer", "n"])
    w = (cells.groupby(["zip3", "date", "payer"], as_index=False).n.sum()
         .pivot_table(index=["zip3", "date"], columns="payer", values="n", fill_value=0)
         .reset_index())
    w["date"] = pd.to_datetime(w.date)

    observed = load_prism(range(2021, 2025))
    w = w.merge(observed, on=["zip3", "date"])
    w["month"] = w.date.dt.month

    historical = load_prism(range(1995, 2015))
    historical["month"] = historical.date.dt.month
    historical = historical[historical.month.isin(MONTHS)]
    references = {
        key: np.sort(group.tmax_c.dropna().to_numpy())
        for key, group in historical.groupby(["zip3", "month"])
    }
    w["tau"] = np.nan
    for key, indexes in w.groupby(["zip3", "month"]).groups.items():
        reference = references.get(key)
        if reference is not None and len(reference):
            w.loc[indexes, "tau"] = (
                np.searchsorted(reference, w.loc[indexes, "tmax_c"].to_numpy(), side="right")
                / len(reference)
            )

    thresholds = pd.read_csv(OUT / "zip3_thresholds.csv", dtype={"zip3": str}).set_index("zip3").q95
    w = w.dropna(subset=["tau", "tmax_c"])
    w = w[w.zip3.isin(thresholds.index)].copy()
    w["dT"] = w.tmax_c - w.zip3.map(thresholds)
    w["all"] = w.commercial + w.medicaid
    return w


def load_prism(years):
    values = pd.concat([
        pd.read_parquet(ZIP3_DAILY / f"prism_zip3_daily_{year}.parquet",
                        columns=["zip3", "date", "tmax_c"])
        for year in years
    ])
    values["date"] = pd.to_datetime(values.date)
    return values


def source_runs(historical_runs):
    """Use the same climate-model ensembles as the two original future windows."""
    original = pd.read_csv(POUT / "exposure.csv").query("threshold == 'fixed' and payer == 'all'")
    expected = {}
    for scenario in SCENARIOS:
        first = set(original.loc[(original.scenario == scenario) & (original.period == "2041-2060"), "model"])
        last = set(original.loc[(original.scenario == scenario) & (original.period == "2081-2100"), "model"])
        if first != last or first - historical_runs.keys() or not first:
            raise ValueError(f"Original climate ensembles differ between windows for {scenario}")
        expected[scenario] = sorted(first)
    return expected


def exposure_metrics(temperature, weights):
    hot_days = 60 * np.sum(weights * (temperature > 0), axis=1)
    mean_dT = np.sum(weights * temperature, axis=1)
    degree_days = 60 * np.sum(weights * np.maximum(temperature, 0), axis=1)
    return np.column_stack((hot_days, mean_dT, degree_days))


def annual_exposure(cohort, runs, years, cache):
    zip3s = sorted(cohort.zip3.unique())
    lat, lon, levels, cell_i, cell_j = locate_grid_cells(zip3s)
    sources = source_runs(runs)
    years = tuple(years)
    expected = {(scenario, model, year): cache / scenario / model / f"{year}.npz"
                for scenario, models in sources.items() for model in models for year in years}
    missing = [key for key, source in expected.items() if not source.is_file()]
    if missing:
        sample = ", ".join(f"{s}/{m}/{y}" for s, m, y in missing[:5])
        raise FileNotFoundError(f"{len(missing)} annual climate summaries missing out of {len(expected)} ({sample})")

    baseline = cohort.dT.to_numpy()
    weights = cohort.loc[:, list(PAYERS)].to_numpy(float).T.copy()
    weights /= weights.sum(axis=1, keepdims=True)
    baseline_metrics = pd.DataFrame(exposure_metrics(baseline, weights), index=PAYERS, columns=METRICS)
    original = pd.read_csv(POUT / "exposure.csv").query("scenario == 'observed'").set_index("payer")
    np.testing.assert_allclose(baseline_metrics, original.loc[list(PAYERS), list(METRICS)], rtol=1e-12)

    zi = pd.Index(zip3s).get_indexer(cohort.zip3)
    mi = cohort.month.to_numpy() - MONTHS[0]
    tau = np.clip(cohort.tau.to_numpy(), levels[0], levels[-1])
    lo = np.clip(np.searchsorted(levels, tau, side="right") - 1, 0, len(levels) - 2)
    frac = (tau - levels[lo]) / (levels[lo + 1] - levels[lo])

    records = []
    for scenario, models in sources.items():
        for model in models:
            qh, model_lat, model_lon, model_levels = load_q(runs[model][HISTORICAL])
            np.testing.assert_array_equal(lat, model_lat)
            np.testing.assert_array_equal(lon, model_lon)
            np.testing.assert_array_equal(levels, model_levels)
            historical = qh[MONTHS - 1][:, :, cell_i, cell_j]
            for year in years:
                with np.load(expected[(scenario, model, year)]) as stored:
                    key = (stored["scenario"].item(), stored["model"].item(), stored["year"].item())
                    if key != (scenario, model, year):
                        raise ValueError(f"Annual climate file identity mismatch for {scenario}/{model}/{year}")
                    np.testing.assert_array_equal(stored["zip3"], zip3s)
                    np.testing.assert_array_equal(stored["months"], MONTHS)
                    np.testing.assert_array_equal(stored["quantile_levels"], levels)
                    counts = stored["n_days"]
                    counts_match = np.array_equal(counts, GREGORIAN_WARM_MONTHS)
                    if not counts_match and not np.array_equal(counts, np.full(MONTHS.size, 30)):
                        raise ValueError(f"Incomplete months for {scenario}/{model}/{year}: {counts.tolist()}")
                    qf = stored["tmax_quantiles"].astype(np.float32)
                    np.testing.assert_equal(qf.shape, historical.shape)
                delta = qf - historical
                if not np.isfinite(delta).all():
                    raise ValueError(f"Missing temperatures at mapped ZIP3s for {scenario}/{model}/{year}")
                daily_shift = delta[mi, lo, zi] * (1 - frac) + delta[mi, lo + 1, zi] * frac
                estimates = exposure_metrics(baseline + daily_shift, weights)
                for payer, values in zip(PAYERS, estimates):
                    records.append((scenario, year, model, payer, *values))
            print(f"{scenario} {model} {years[0]}–{years[-1]} complete", flush=True)
    return pd.DataFrame(records, columns=["scenario", "year", "model", "payer", *METRICS]), baseline_metrics


def summarize_exposure(exposure):
    groups = exposure.groupby(["scenario", "year", "payer"])
    summaries = []
    for metric in METRICS:
        values = groups[metric]
        summaries.extend([
            values.median().rename(f"{metric}_median"),
            values.quantile(.10).rename(f"{metric}_p10"),
            values.quantile(.90).rename(f"{metric}_p90"),
            values.std().rename(f"{metric}_sd"),
        ])
    return pd.concat([groups.size().rename("climate_models"), *summaries], axis=1).reset_index()


def project_acute_care(exposure, observed):
    results = pd.read_csv(OUT / "ncc_results.csv").query("timing == '60day' and cluster == 'zip3' and exposure == 'dT'")
    results = results[results.outcome.isin(OUTCOMES) & results.group.isin(PAYERS[:2])]
    results = results.set_index(["outcome", "group"], verify_integrity=True)
    rng = np.random.default_rng(20261118)
    coefficient_se = (results.ci_high - results.ci_low) / (2 * 1.96)
    coefficient_draws = {key: rng.normal(results.loc[key, "estimate"], se, N_DRAWS)
                         for key, se in coefficient_se.items()}

    records = []
    for scenario, data in exposure.groupby("scenario", sort=True):
        models = sorted(data.model.unique())
        selection = rng.integers(len(models), size=N_DRAWS)
        shifts = {}
        for payer in PAYERS[:2]:
            projected = data[data.payer == payer].pivot(index="year", columns="model", values="mean_dT")
            shifts[payer] = projected.loc[:, models] - observed.loc[payer, "mean_dT"]

        for outcome in OUTCOMES:
            commercial = results.loc[(outcome, "commercial"), "baseline"]
            for payer, kind, coefficient_payer in (
                ("commercial", "estimated", "commercial"),
                ("medicaid", "estimated", "medicaid"),
                ("medicaid", "potential_need", "commercial"),
            ):
                key = (outcome, coefficient_payer)
                baseline = results.loc[(outcome, payer), "baseline"]
                scale = 1000 * baseline / commercial if kind == "potential_need" else 1000
                changes = shifts[payer].to_numpy()
                draws = changes[:, selection] * coefficient_draws[key] * scale
                low, center, high = np.quantile(draws, [.025, .5, .975], axis=1)
                median_change = np.median(changes, axis=1)
                coef_se = np.abs(median_change * scale) * coefficient_se.loc[key]
                for year, change, point, lower, upper, sd, se in zip(
                    shifts[payer].index, median_change, center, low, high, draws.std(axis=1, ddof=1), coef_se
                ):
                    records.append((outcome, scenario, year, payer, kind, len(models), 1000 * baseline,
                                    change, point, lower, upper, sd, se))
    return pd.DataFrame(records, columns=[
        "outcome", "scenario", "year", "payer", "kind", "climate_models", "baseline_per100k",
        "exposure_change", "per100k", "per100k_low", "per100k_high", "per100k_sd", "per100k_coefficient_se",
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-year", type=int, default=2026)
    parser.add_argument("--end-year", type=int, default=2100)
    parser.add_argument("--cache", type=Path, default=CLIMATE_CACHE)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if not 2015 <= args.start_year <= args.end_year <= 2100:
        parser.error("Choose an increasing year range within 2015–2100.")
    years = range(args.start_year, args.end_year + 1)
    runs, _ = catalog()
    exposure, baseline = annual_exposure(prepare_cohort(), runs, years, args.cache)
    acute = project_acute_care(exposure, baseline)
    args.out.mkdir(parents=True, exist_ok=True)
    exposure.to_csv(args.out / "exposure_by_model.csv", index=False)
    summarize_exposure(exposure).to_csv(args.out / "exposure_summary.csv", index=False)
    acute.to_csv(args.out / "acute_care.csv", index=False)
    series = source_runs(runs)
    (args.out / "run_metadata.json").write_text(json.dumps({
        "first_year": years.start, "last_year": years.stop - 1, "model_names": series,
        "climate_reference": "1995–2014",
        "future_input": "Calendar-month quantiles of daily Tmax from individual model years",
        "observed_cohort": "2021–2024",
        "exposure_intervals": "10th–90th percentiles across climate models",
        "acute_care_intervals": "Central 95% across joint climate-model and coefficient draws",
        "per100k_coefficient_se": "ZIP3-clustered coefficient standard error scaled by the median climate shift",
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
