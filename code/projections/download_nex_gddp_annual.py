"""Cache year-specific NEX-GDDP-CMIP6 v2.0 temperature quantiles for study ZIP3s."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import io
import json
from pathlib import Path
import re
import tempfile
import threading
import time

import numpy as np
import pandas as pd
import requests
import xarray as xr

from build_projections import MONTHS, OUT, catalog
from build_projections_annual import CLIMATE_CACHE, locate_grid_cells, source_runs as original_runs
from download_nex_gddp import NCSS, QUANTILES


FIRST_YEAR, LAST_YEAR = 2026, 2100
SOURCE_VERSION = re.compile(r"_\d{4}(_v2\.0\.nc)$")
THREAD = threading.local()


@dataclass(frozen=True)
class Source:
    model: str
    scenario: str
    variant: str
    prototype: str

    def filename(self, year):
        return SOURCE_VERSION.sub(rf"_{year}\1", self.prototype)


def source_runs():
    """Use the existing eligible runs, realizations, and file version."""
    runs, _ = catalog()
    for scenario, models in original_runs(runs).items():
        for model in models:
            with np.load(runs[model][(scenario, "2041-2060")]) as entry:
                variant = entry["variant"].item()
                prototypes = entry["files"]
                prototype = str(prototypes[0])
                if any(not SOURCE_VERSION.search(name) for name in prototypes):
                    raise ValueError(f"Unexpected source version for {model} {scenario}")
            yield Source(model, scenario, variant, prototype)


def locate_reference_cells():
    """Select the same valid historical NASA cells used by the existing projections."""
    zips = pd.read_csv(OUT / "projections" / "period" / "zip3_map.csv", dtype={"zip3": str}).zip3
    zip3 = np.array(sorted(zips.unique()), dtype="U3")
    lat, lon, levels, iy, ix = locate_grid_cells(zip3)
    if not np.array_equal(levels, QUANTILES):
        raise ValueError("Historical NASA reference has an incompatible quantile grid")
    return zip3, lat[iy], (lon[ix] + 180) % 360 - 180


def select_cells(values, targets):
    indices = np.abs(values[:, None] - targets).argmin(axis=0)
    np.testing.assert_allclose(values[indices], targets, rtol=0, atol=1e-6)
    return indices


def download_payload(source, year):
    if not hasattr(THREAD, "session"):
        THREAD.session = requests.Session()
    filename = source.filename(year)
    base_model = source.model.removesuffix("_gr2")
    url = f"{NCSS}/{base_model}/{source.scenario}/{source.variant}/tasmax/{filename}"
    params = {
        "var": "tasmax", "north": 50, "south": 24, "west": 234, "east": 294,
        "horizStride": 1, "time_start": f"{year}-05-01T00:00:00Z",
        "time_end": f"{year}-11-01T00:00:00Z", "accept": "netcdf4",
    }
    for attempt in range(4):
        try:
            with THREAD.session.get(url, params=params, timeout=(15, 120)) as response:
                response.raise_for_status()
                body = response.content
                if body[:8] != b"\x89HDF\r\n\x1a\n":
                    raise ValueError("NASA response did not contain a NetCDF4 file")
                return body
        except requests.HTTPError as error:
            status = error.response.status_code
            if status not in (408, 429, 500, 502, 503, 504) or attempt == 3:
                raise
            retry_after = error.response.headers.get("Retry-After", "")
            time.sleep(max(3 * 2**attempt, int(retry_after) if retry_after.isdigit() else 0))
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 3:
                raise
            time.sleep(3 * 2**attempt)


def monthly_quantiles(payload, target_lat, target_lon, year):
    with xr.open_dataset(io.BytesIO(payload), engine="h5netcdf") as dataset:
        dates = dataset.time.dt
        if not np.all(dates.year.values == year):
            raise ValueError(f"NASA returned dates outside {year}")
        calendar_month = dates.month.values
        calendar_day = dates.day.values
        days_in_month = dates.days_in_month.values
        lat_i = select_cells(dataset.lat.values, target_lat)
        normalized_lon = (dataset.lon.values + 180) % 360 - 180
        lon_i = select_cells(normalized_lon, target_lon)
        cube = dataset.tasmax.transpose("time", "lat", "lon").values
        values = cube[:, lat_i, lon_i].astype(np.float32) - np.float32(273.15)
    counts = []
    for month in MONTHS:
        in_month = calendar_month == month
        actual = np.sort(calendar_day[in_month])
        if not actual.size or not np.array_equal(actual, np.arange(1, days_in_month[in_month][0] + 1)):
            raise ValueError(f"Incomplete calendar days for {year}-{month:02d}: {actual.tolist()}")
        counts.append(actual.size)
    quantile = np.quantile if np.isfinite(values).all() else np.nanquantile
    q = np.stack([quantile(values[calendar_month == m], QUANTILES, axis=0) for m in MONTHS])
    if not np.isfinite(q).all():
        raise ValueError(f"Missing temperature values on selected ZIP3 grid cells for {year}")
    return q.astype(np.float32), np.array(counts)


def checkpoint(cache, source, year):
    return cache / source.scenario / source.model / f"{year}.npz"


def save_one(source, year, out, zip3, target_lat, target_lon):
    dest = checkpoint(out, source, year)
    payload = download_payload(source, year)
    q, counts = monthly_quantiles(payload, target_lat, target_lon, year)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".npz.part", delete=False) as file:
            temporary = Path(file.name)
            np.savez_compressed(file, model=source.model, scenario=source.scenario, year=year,
                                zip3=zip3, months=MONTHS, quantile_levels=QUANTILES,
                                tmax_quantiles=q, source_file=source.filename(year), n_days=counts)
        temporary.replace(dest)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=FIRST_YEAR)
    parser.add_argument("--end", type=int, default=LAST_YEAR)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--scenarios", choices=("ssp245", "ssp585"), nargs="+")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--out", type=Path, default=CLIMATE_CACHE)
    args = parser.parse_args()
    if not 2015 <= args.start <= args.end <= LAST_YEAR:
        parser.error("Select a period within 2015–2100")
    if args.workers < 1:
        parser.error("The worker count must be positive")

    sources = [source for source in source_runs()
               if (args.models is None or source.model in args.models)
               and (args.scenarios is None or source.scenario in args.scenarios)]
    if not sources:
        parser.error("No model runs matched the selection")
    expected = [(source, year) for year in range(args.start, args.end + 1) for source in sources]
    pending = [(source, year) for source, year in expected
               if not checkpoint(args.out, source, year).exists()]
    print(f"Runs by scenario: {dict(Counter(s.scenario for s in sources))}. "
          f"Cached {len(expected) - len(pending):,}/{len(expected):,}; "
          f"queued {len(pending):,} for {args.start}–{args.end}.", flush=True)
    if not pending:
        return

    args.out.mkdir(parents=True, exist_ok=True)
    zip3, target_lat, target_lon = locate_reference_cells()
    print(f"Quantiles will cover {len(zip3):,} ZIP3s across May–October.", flush=True)
    failures = 0
    start_time = time.monotonic()
    log_path = args.out.parent / "annual_download_failures.jsonl"
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(save_one, source, year, args.out, zip3, target_lat, target_lon):
                   (source, year) for source, year in pending}
        for completed, future in enumerate(as_completed(futures), start=1):
            source, year = futures[future]
            try:
                future.result()
            except Exception as error:
                failures += 1
                record = {"model": source.model, "scenario": source.scenario, "year": year,
                          "error": str(error)}
                with log_path.open("a", encoding="utf-8") as log:
                    log.write(json.dumps(record) + "\n")
                print(f"Failed {source.model} {source.scenario} {year}: {error}", flush=True)
            if completed == 1 or completed % 25 == 0 or completed == len(pending):
                elapsed = time.monotonic() - start_time
                print(f"Saved {completed - failures:,}/{len(pending):,} pending files "
                      f"({failures:,} failed) after {elapsed / 60:.1f} min.", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
