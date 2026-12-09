"""Download NASA NEX-GDDP-CMIP6 daily Tmax for the contiguous US and reduce it to monthly quantiles.

For every model, experiment and period, daily tasmax is fetched one year at a time through the
NCCS THREDDS NetCDF Subset Service (contiguous-US box only, ~16 MB per year instead of ~244 MB),
converted to °C, and summarized per 0.25° grid cell and calendar month as quantiles. These
quantiles are what the delta method needs: projected change = future quantile − historical quantile,
added to the observed PRISM series.

Raw yearly files are staged in a local temp folder (not OneDrive) and deleted once their period
is summarized. Re-running skips periods whose summary already exists, so the job can be resumed.

Usage:
    python download_nex_gddp.py --dry-run                 # list what would be downloaded
    python download_nex_gddp.py --models ACCESS-CM2       # pilot on one model
    python download_nex_gddp.py                           # all models
"""
import argparse
import json
import re
import shutil
import tempfile
import time
import urllib.request
import warnings
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import xarray as xr

CATALOG = "https://ds.nccs.nasa.gov/thredds/catalog/AMES/NEX/GDDP-CMIP6"
NCSS = "https://ds.nccs.nasa.gov/thredds/ncss/grid/AMES/NEX/GDDP-CMIP6"
SUBSET = "var=tasmax&north=50&south=24&west=234&east=294&horizStride=1&temporal=all&accept=netcdf4"

PERIODS = {
    "historical": [(1995, 2014)],
    "ssp245": [(2041, 2060), (2081, 2100)],
    "ssp585": [(2041, 2060), (2081, 2100)],
}
QUANTILES = np.array([0.5, 1, 2.5, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50,
                      55, 60, 65, 70, 75, 80, 85, 90, 95, 97.5, 99, 99.5]) / 100
SCALE = 100          # store °C × 100 as int16, matching the PRISM tract files
FILL = -32768

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = PROJECT / "outputs" / "climate_models" / "nex_gddp_cmip6"
DEFAULT_STAGING = Path(tempfile.gettempdir()) / "nex_gddp_staging"

NS_T = "{http://www.unidata.ucar.edu/namespaces/thredds/InvCatalog/v1.0}"
NS_XLINK = "{http://www.w3.org/1999/xlink}"
FILE_RE = re.compile(r"_(\d{4})(?:_v(\d+)\.(\d+))?\.nc$")


def read_catalog(path):
    """Return (sub-catalog titles, .nc file names) for a THREDDS catalog path."""
    url = f"{CATALOG}/{path}/catalog.xml" if path else f"{CATALOG}/catalog.xml"
    with urllib.request.urlopen(url, timeout=120) as r:
        root = ET.fromstring(r.read())
    refs = [e.get(f"{NS_XLINK}title") for e in root.iter(f"{NS_T}catalogRef")]
    files = [e.get("name") for e in root.iter(f"{NS_T}dataset") if e.get("name", "").endswith(".nc")]
    return refs, files


def latest_file_per_year(files):
    """Map year -> file name, keeping the highest version when several exist."""
    best = {}
    for name in files:
        m = FILE_RE.search(name)
        if not m:
            continue
        year, version = int(m.group(1)), (int(m.group(2) or 0), int(m.group(3) or 0))
        if year not in best or version > best[year][0]:
            best[year] = (version, name)
    return {year: name for year, (_, name) in best.items()}


def plan_model(model):
    """List (experiment, variant, start, end, {year: file}) tasks available for one model."""
    tasks, notes = [], []
    experiments, _ = read_catalog(model)
    for exp, periods in PERIODS.items():
        if exp not in experiments:
            notes.append(f"{exp} not available")
            continue
        variants, _ = read_catalog(f"{model}/{exp}")
        variant = sorted(variants)[0]
        variables, _ = read_catalog(f"{model}/{exp}/{variant}")
        if "tasmax" not in variables:
            notes.append(f"{exp}/{variant} has no tasmax")
            continue
        by_year = latest_file_per_year(read_catalog(f"{model}/{exp}/{variant}/tasmax")[1])
        for start, end in periods:
            years = range(start, end + 1)
            missing = [y for y in years if y not in by_year]
            if missing:
                notes.append(f"{exp} {start}-{end} missing years {missing}")
                continue
            tasks.append((exp, variant, start, end, {y: by_year[y] for y in years}))
    return tasks, notes


def fetch(url, dest, retries=4):
    """Download url to dest, retrying with backoff; verify the result is a netCDF4/HDF5 file."""
    tmp = dest.with_suffix(".part")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=900) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
            with open(tmp, "rb") as f:
                if f.read(4) != b"\x89HDF":
                    raise IOError("response is not a netCDF4 file")
            tmp.replace(dest)
            return
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(30 * (attempt + 1))


def summarize(paths):
    """Monthly quantiles, means and day counts per grid cell from a list of yearly files."""
    by_month = {m: [] for m in range(1, 13)}
    lat = lon = calendar = None
    for path in paths:
        with xr.open_dataset(path, engine="h5netcdf") as ds:
            tmax_c = ds.tasmax.values.astype(np.float32) - np.float32(273.15)
            months = ds.time.dt.month.values
            lat, lon = ds.lat.values, ds.lon.values
            calendar = ds.time.encoding.get("calendar")
        for m in range(1, 13):
            by_month[m].append(tmax_c[months == m])

    shape = (12, len(QUANTILES), len(lat), len(lon))
    quantiles = np.full(shape, FILL, dtype=np.int16)
    means = np.full((12, len(lat), len(lon)), FILL, dtype=np.int16)
    n_days = np.zeros(12, dtype=np.int32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN ocean cells
        for m in range(1, 13):
            values = np.concatenate(by_month[m], axis=0)
            n_days[m - 1] = values.shape[0]
            q = np.nanquantile(values, QUANTILES, axis=0)
            quantiles[m - 1] = np.where(np.isnan(q), FILL, np.round(q * SCALE)).astype(np.int16)
            mu = np.nanmean(values, axis=0)
            means[m - 1] = np.where(np.isnan(mu), FILL, np.round(mu * SCALE)).astype(np.int16)
    return dict(lat=lat, lon=lon, quantile_levels=QUANTILES, month=np.arange(1, 13),
                tmax_quantiles=quantiles, tmax_mean=means, n_days=n_days,
                scale=SCALE, fill=FILL, calendar=str(calendar))


def run_task(model, task, out_dir, staging, workers, log):
    exp, variant, start, end, files = task
    out_path = out_dir / f"{model}_{exp}_{variant}_{start}-{end}.npz"
    if out_path.exists():
        return
    task_dir = staging / f"{model}_{exp}_{start}"
    task_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        jobs = {year: (f"{NCSS}/{model}/{exp}/{variant}/tasmax/{name}?{SUBSET}", task_dir / name)
                for year, name in files.items()}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda job: job[1].exists() or fetch(*job), jobs.values()))
        summary = summarize([dest for _, dest in jobs.values()])
        np.savez_compressed(out_path, model=model, experiment=exp, variant=variant,
                            period=np.array([start, end]), files=np.array(list(files.values())),
                            **summary)
        log(dict(model=model, experiment=exp, variant=variant, period=f"{start}-{end}",
                 status="ok", seconds=round(time.time() - t0)))
    except Exception as e:
        log(dict(model=model, experiment=exp, variant=variant, period=f"{start}-{end}",
                 status="failed", error=repr(e)))
    finally:
        shutil.rmtree(task_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="*", help="model names (default: all in the catalog)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--staging", type=Path, default=DEFAULT_STAGING)
    parser.add_argument("--workers", type=int, default=4, help="parallel downloads per period")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "download_log.jsonl"

    def log(record):
        record["time"] = datetime.now().isoformat(timespec="seconds")
        print(json.dumps(record), flush=True)
        if not args.dry_run:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

    models = args.models or read_catalog("")[0]
    for model in models:
        try:
            tasks, notes = plan_model(model)
        except Exception as e:
            log(dict(model=model, status="catalog_failed", error=repr(e)))
            continue
        for note in notes:
            log(dict(model=model, status="skipped", note=note))
        if args.dry_run:
            for exp, variant, start, end, files in tasks:
                print(f"{model} {exp} {variant} {start}-{end}: {len(files)} files")
            continue
        for task in tasks:
            run_task(model, task, args.out, args.staging, args.workers, log)


if __name__ == "__main__":
    main()
