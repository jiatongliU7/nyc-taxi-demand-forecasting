"""Download the public inputs. Existing completed files are reused."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import subprocess
import truststore

import fsspec.parquet
import pyarrow.parquet as pq

TLC = "https://d37ci6vzurychx.cloudfront.net"
NOAA = "https://noaa-global-hourly-pds.s3.us-east-1.amazonaws.com"
MONTHS = ["2022-12"] + [f"{year}-{month:02}" for year in (2023, 2024) for month in range(1, 13)]
TRIPS = {"yellow": "yellow", "fhvhv": "hvfhv"}
URLS = {
    **{f"{prefix}_tripdata_{month}.parquet": f"{TLC}/trip-data/{prefix}_tripdata_{month}.parquet"
       for prefix in TRIPS for month in MONTHS},
    "taxi_zone_lookup.csv": f"{TLC}/misc/taxi_zone_lookup.csv",
    "taxi_zones.zip": f"{TLC}/misc/taxi_zones.zip",
    **{f"weather_{year}.csv": f"{NOAA}/{year}/72505394728.csv" for year in (2022, 2023, 2024, 2025)},
}


def fetch_file(url, target):
    subprocess.run(["curl", "-fLsS", "--retry", "5", "--retry-all-errors", "--max-time", "240",
                    url, "-o", str(target)], check=True)


def project(source, target, columns):
    source = pq.ParquetFile(source)
    schema = source.schema_arrow.empty_table().select(columns).schema
    with pq.ParquetWriter(target, schema, compression="zstd") as writer:
        for batch in source.iter_batches(columns=columns, batch_size=500_000):
            writer.write_batch(batch)
    if pq.ParquetFile(target).metadata.num_rows != source.metadata.num_rows:
        raise OSError("Projected row count disagrees with the official source footer")


def download_hvfhv(url, partial):
    columns = ["pickup_datetime", "dropoff_datetime", "PULocationID", "DOLocationID"]
    for attempt in range(2):
        try:
            with fsspec.parquet.open_parquet_file(
                url, columns=columns, engine="pyarrow", max_gap=64 * 1024,
                max_block=24 * 1024 * 1024, footer_sample_size=256 * 1024,
                storage_options={"client_kwargs": {"trust_env": True}},
            ) as remote:
                project(remote, partial, columns)
            return
        except (OSError, ValueError, TypeError) as error:
            print(f"Range download attempt {attempt + 1} failed for {partial.name}: {error}", flush=True)
    # Some CDN responses carry invalid range metadata. Download the full file once,
    # validate it as Parquet and keep the same four-column projection.
    full = partial.with_suffix(".full.part")
    try:
        fetch_file(url + "?download=1", full)
        project(full, partial, columns)
    finally:
        full.unlink(missing_ok=True)


def download(folder, name):
    target = folder / name
    if target.is_file() and target.stat().st_size:
        return
    partial = target.with_suffix(target.suffix + ".part")
    if name.startswith("fhvhv_tripdata"):
        download_hvfhv(URLS[name], partial)
    else:
        fetch_file(URLS[name], partial)
    partial.replace(target)
    print(name, target.stat().st_size, flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--group", choices=("all", "aux", "yellow", "hvfhv"), default="all")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.source.mkdir(parents=True, exist_ok=True)
    names = {
        "all": list(URLS),
        "aux": [name for name in URLS if not name.endswith(".parquet")],
        "yellow": [name for name in URLS if name.startswith("yellow")],
        "hvfhv": [name for name in URLS if name.startswith("fhvhv")],
    }[args.group]
    truststore.inject_into_ssl()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda name: download(args.source, name), names))
