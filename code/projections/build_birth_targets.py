"""Construct seasonal, payer-specific hospital delivery margins from public U.S. natality data."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile


PROJECT = Path(__file__).resolve().parents[2]
INPUTS = PROJECT / "data" / "natality"
TARGETS = PROJECT / "outputs" / "projections" / "targets"
ARCHIVE = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/DVS/natality/"
YEARS = (2021, 2022, 2023, 2024)
PAYERS = {ord("1"): "medicaid", ord("2"): "commercial"}
NATIONAL = INPUTS / "nvss_national_delivery_factors.csv"
STATE = INPUTS / "nvss_state_payer_annual_2021_2024.csv"


@contextmanager
def read_records(path):
    with ZipFile(path) as archive:
        member = max(archive.infolist(), key=lambda item: item.file_size)
        if member.compress_type != 9:
            with archive.open(member) as records:
                yield records
            return
    candidates = [shutil.which("unzip"), "C:/Program Files/Git/usr/bin/unzip.exe"]
    unzip = next((name for name in candidates if name and Path(name).is_file()), None)
    if not unzip:
        raise RuntimeError("A Deflate64-capable unzip executable is needed for this CDC ZIP.")
    with subprocess.Popen([unzip, "-p", str(path), member.filename], stdout=subprocess.PIPE, bufsize=1024 * 1024) as process:
        yield process.stdout
        process.stdout.close()
        if process.wait():
            raise RuntimeError(f"Could not extract {member.filename}")


def summarize_national_file(year):
    filename = ("nat" if year <= 2022 else "Nat") + f"{year}us.zip"
    age_groups = ["<20", "20-24", "25-29", "30-34", "35-39", "40+"]
    births = Counter()
    hospital_records = Counter()
    with tempfile.TemporaryDirectory(prefix="nvss_payer_") as cache:
        path = Path(cache) / filename
        with urlopen(ARCHIVE + filename, timeout=180) as response, path.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        print(f"Downloaded {year}", flush=True)
        with read_records(path) as records:
            for row in records:
                if row[103] not in b"123" or row[435] not in PAYERS:
                    continue
                payer = PAYERS[row[435]]
                births[payer] += 1
                if row[49] != ord("1"):
                    continue
                age = int(row[74:76])
                age_group = age_groups[sum(age >= cut for cut in (20, 25, 30, 35, 40))]
                month = int(row[12:14])
                plurality = int(row[453:454])
                assert 1 <= plurality <= 5
                hospital_records[month, payer, age_group, plurality] += 1
    deliveries = defaultdict(float)
    for (month, payer, age_group, plurality), count in hospital_records.items():
        deliveries[month, payer, age_group] += count / plurality
    print(f"Counted {year}: {births}", flush=True)
    return [[year, month, payer, age_group, births[payer], deliveries[month, payer, age_group]]
            for month, payer, age_group in sorted(deliveries)]


def derive_targets():
    with STATE.open(newline="", encoding="utf-8-sig") as source:
        annual = list(csv.DictReader(source))
    with NATIONAL.open(newline="", encoding="utf-8-sig") as source:
        national = list(csv.DictReader(source))
    factors = defaultdict(float)
    age_factors = {}
    for row in national:
        year, month, payer = int(row["year"]), int(row["month"]), row["payer"]
        total = int(row["national_annual_live_births"])
        field = "medicaid_live_births" if payer == "medicaid" else "private_live_births"
        assert total == sum(int(s[field]) for s in annual if int(s["year"]) == year)
        factor = float(row["national_monthly_hospital_delivery_equivalents"]) / total
        factors[year, month, payer] += factor
        age_factors[year, month, payer, row["age_group"]] = factor
    targets = defaultdict(float)
    age_targets = defaultdict(float)
    for row in annual:
        if row["state"] in {"AK", "HI"}:
            continue
        for month in (5, 6, 7, 8):
            for payer, column in (("medicaid", "medicaid_live_births"), ("commercial", "private_live_births")):
                targets[row["state"], month, payer] += int(row[column]) * factors[int(row["year"]), month, payer] / len(YEARS)
                for age_group in ("<20", "20-24", "25-29", "30-34", "35-39", "40+"):
                    age_targets[month, payer, age_group] += int(row[column]) * age_factors[int(row["year"]), month, payer, age_group] / len(YEARS)
    assert len(targets) == 49 * 4 * 2
    TARGETS.mkdir(parents=True, exist_ok=True)
    with (TARGETS / "targets.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["state", "month", "payer", "target_deliveries"])
        writer.writerows([*k, f"{v:.9f}"] for k, v in sorted(targets.items()))
    with (TARGETS / "age_targets.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["month", "payer", "age_group", "target_deliveries"])
        writer.writerows([*k, f"{v:.9f}"] for k, v in sorted(age_targets.items()))
    for month in (5, 6, 7, 8):
        for payer in PAYERS.values():
            geo_sum = sum(v for (_, m, p), v in targets.items() if m == month and p == payer)
            age_sum = sum(v for (m, p, _), v in age_targets.items() if m == month and p == payer)
            assert abs(geo_sum - age_sum) < 1e-6
    print({payer: sum(v for (_, _, p), v in targets.items() if p == payer) for payer in PAYERS.values()})


if __name__ == "__main__":
    if not NATIONAL.exists():
        with ThreadPoolExecutor(max_workers=4) as pool:
            year_data = list(pool.map(summarize_national_file, YEARS))
        with NATIONAL.open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(["year", "month", "payer", "age_group", "national_annual_live_births", "national_monthly_hospital_delivery_equivalents"])
            for records in year_data:
                writer.writerows(records)
    derive_targets()
