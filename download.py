"""Download the public inputs. Existing completed files are reused."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import argparse
import subprocess
import sys
from threading import Lock
import truststore

from aiohttp import ClientError
import fsspec.parquet
from fsspec.implementations.http import HTTPFileSystem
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
PRINT_LOCK = Lock()


class SequentialHTTPFileSystem(HTTPFileSystem):
    """Read Parquet ranges one at a time and stop at the first HTTP error."""

    async def _cat_ranges(self, paths, starts, ends, **kwargs):
        # fsspec's default batches many requests and can return exceptions as
        # data. Serial reads avoid bursts and preserve the actual HTTP error.
        return [await self._cat_file(path, start=start, end=end)
                for path, start, end in zip(paths, starts, ends)]


def http_status(error):
    """Find HTTP errors hidden by fsspec's FileNotFoundError wrapper."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        status = getattr(error, "status", None)
        if status:
            return status
        error = error.__cause__ or error.__context__
    return None


def log(message):
    # curl workers must not write directly to the same terminal.
    with PRINT_LOCK:
        print(message, flush=True)


def run_curl(url, options):
    command = ["curl", "-fLsS", "--retry", "5", "--retry-connrefused",
               "--connect-timeout", "30", "--max-time", "240",
               "--write-out", "%{http_code}", *options, url]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True) as process:
        try:
            while True:
                try:
                    stdout, stderr = process.communicate(timeout=0.2)
                    break
                except subprocess.TimeoutExpired:
                    # Bounded waits let Windows deliver Ctrl+C to the main thread.
                    continue
        except BaseException:
            process.kill()
            process.communicate()
            raise
        result = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
    if result.returncode:
        status = result.stdout.strip() or "unknown"
        detail = " ".join(result.stderr.split())
        hint = (" Access was denied. Check this URL and the proxy/VPN settings "
                "in the same terminal; HTTP 403 is not retried."
                if status == "403" else "")
        raise OSError(f"HTTP {status}, curl exit {result.returncode}: {url}\n{detail}{hint}")
    return result.stdout.strip()


def fetch_file(url, target):
    run_curl(url, ["-o", str(target)])


def check_url(name):
    # HEAD checks access without downloading the multi-GB monthly inputs.
    import os
    status = run_curl(URLS[name], ["--head", "-o", os.devnull])
    log(f"HTTP {status} {name}: {URLS[name]}")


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
    fs = SequentialHTTPFileSystem(client_kwargs={"trust_env": True})
    for attempt in range(2):
        try:
            with fsspec.parquet.open_parquet_file(
                url, columns=columns, engine="pyarrow", max_gap=64 * 1024,
                max_block=24 * 1024 * 1024, footer_sample_size=256 * 1024,
                fs=fs,
            ) as remote:
                project(remote, partial, columns)
            return
        except (OSError, ValueError, TypeError, ClientError) as error:
            status = http_status(error)
            if status in (401, 403, 404):
                raise OSError(
                    f"HTTP {status}: {url}. The server rejected access; stopping without "
                    "range retries or a full-file request. For 403, wait before retrying "
                    "and check access from the same network. Completed files are kept."
                ) from error
            log(f"Range download attempt {attempt + 1} failed for {partial.name} "
                f"({url}): {type(error).__name__}: {error}")
    # Some CDN responses carry invalid range metadata. Download the full file once,
    # validate it as Parquet and keep the same four-column projection.
    full = partial.with_suffix(".full.part")
    try:
        log(f"Falling back to a full-file download: {url}")
        fetch_file(url, full)
        project(full, partial, columns)
    finally:
        full.unlink(missing_ok=True)


def download(folder, name):
    target = folder / name
    if target.is_file() and target.stat().st_size:
        return
    partial = target.with_suffix(target.suffix + ".part")
    log(f"Downloading {name}")
    try:
        if name.startswith("fhvhv_tripdata"):
            download_hvfhv(URLS[name], partial)
        else:
            fetch_file(URLS[name], partial)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    log(f"Downloaded {name}: {target.stat().st_size} bytes")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--group", choices=("all", "aux", "yellow", "hvfhv"), default="all")
    parser.add_argument("--workers", type=int, default=1,
                        help="concurrent downloads (default: 1, interruptible sequential mode)")
    parser.add_argument("--check", action="store_true",
                        help="check HTTP access to selected URLs without downloading data")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if not args.check:
        args.source.mkdir(parents=True, exist_ok=True)
    names = {
        "all": list(URLS),
        "aux": [name for name in URLS if not name.endswith(".parquet")],
        "yellow": [name for name in URLS if name.startswith("yellow")],
        "hvfhv": [name for name in URLS if name.startswith("fhvhv")],
    }[args.group]
    truststore.inject_into_ssl()
    failures = 0

    def action(name):
        if args.check:
            check_url(name)
        else:
            download(args.source, name)

    if args.workers == 1:
        # Keep blocking I/O in the main thread so Ctrl+C can stop the download
        # instead of waiting for a pool worker during executor shutdown.
        for name in names:
            try:
                action(name)
            except (OSError, ValueError, TypeError, ClientError) as error:
                failures += 1
                log(f"FAILED {name} ({URLS[name]}): {error}")
                if not args.check:
                    break
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(action, name): name for name in names}
            for future in as_completed(futures):
                if future.cancelled():
                    continue
                try:
                    future.result()
                except (OSError, ValueError, TypeError, ClientError) as error:
                    failures += 1
                    name = futures[future]
                    log(f"FAILED {name} ({URLS[name]}): {error}")
                    if not args.check:
                        for pending in futures:
                            pending.cancel()
    if failures:
        log(f"{failures} file(s) failed. Completed files are kept; rerun to retry.")
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        log("Interrupted. Completed files are kept; rerun to continue.")
        sys.exit(130)
