"""Create hourly NYC TLC demand features from the downloaded public source files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
import pyarrow as pa
import pyarrow.parquet as pq
import shapefile
from shapely import STRtree, make_valid
from shapely.geometry import shape

TZ = "America/New_York"
START = pd.Timestamp("2022-12-01", tz=TZ)
OUTPUT_START = pd.Timestamp("2023-01-01", tz=TZ)
END = pd.Timestamp("2025-01-01", tz=TZ)
HOURS = pd.date_range(START, END, freq="h", inclusive="left")
MONTHS = pd.period_range("2022-12", "2024-12", freq="M")
SERVICES = {
    "yellow": ("yellow", "tpep_pickup_datetime", "tpep_dropoff_datetime"),
    "hvfhv": ("fhvhv", "pickup_datetime", "dropoff_datetime"),
}
LAGS = (1, 2, 3, 24, 168)
HOUR_US = 3_600_000_000


def encoded_zones(values, inverse):
    valid = (values >= 0) & (values < len(inverse))
    result = np.full(len(values), -1, dtype=np.int32)
    result[valid] = inverse[values[valid].astype(int)]
    return result


def local_times(series):
    return pd.DatetimeIndex(series).tz_localize(TZ, ambiguous="NaT", nonexistent="NaT").as_unit("us")


def summarize_month(root, month, service, inverse, zone_count):
    prefix, pickup_name, dropoff_name = SERVICES[service]
    start = month.start_time
    end = (month + 1).start_time
    start_us = start.tz_localize(TZ).as_unit("us").asm8.astype("int64")
    first_hour = (start_us - START.as_unit("us").asm8.astype("int64")) // HOUR_US
    month_hours = (end.tz_localize(TZ).as_unit("us").asm8.astype("int64") - start_us) // HOUR_US
    # The last six trip hours may spill into the next source month.
    dims = (month_hours + 6, zone_count)
    pickups, dropoffs, seconds = (np.zeros(dims, dtype=np.int64) for _ in range(3))
    stats = dict(service=service, source_month=str(month), rows_read=0, in_month_pickup=0,
                 unresolved_pickup_clock=0, retained_pickups=0, retained_dropoffs=0)
    source = root / f"{prefix}_tripdata_{month}.parquet"
    for batch in pq.ParquetFile(source).iter_batches(
        batch_size=500_000, columns=[pickup_name, dropoff_name, "PULocationID", "DOLocationID"]
    ):
        pu, do, origin, dest = [column.to_numpy(zero_copy_only=False) for column in batch.columns]
        in_month = (pu >= start.to_datetime64()) & (pu < end.to_datetime64())
        local_pu = local_times(pu[in_month])
        local_do = local_times(do[in_month])
        pu_zone = encoded_zones(origin[in_month], inverse)
        do_zone = encoded_zones(dest[in_month], inverse)
        pu_valid = ~local_pu.isna()
        do_valid = ~local_do.isna()
        pickup_valid = pu_valid & (pu_zone >= 0)
        pu_hour = (local_pu.asi8[pickup_valid] - start_us) // HOUR_US
        pu_key = pu_hour * zone_count + pu_zone[pickup_valid]
        pickups += np.bincount(pu_key, minlength=pickups.size).reshape(dims)

        with np.errstate(over="ignore"):
            duration_us = local_do.asi8 - local_pu.asi8
        # Drop-offs contribute at completion, including rides from outside the five boroughs.
        dropoff_valid = pu_valid & do_valid & (do_zone >= 0) & (duration_us > 0) & (duration_us <= 6 * HOUR_US)
        do_hour = (local_do.asi8[dropoff_valid] - start_us) // HOUR_US
        do_key = do_hour * zone_count + do_zone[dropoff_valid]
        dropoffs += np.bincount(do_key, minlength=dropoffs.size).reshape(dims)
        duration_seconds = duration_us[dropoff_valid] / 1_000_000
        seconds += np.rint(np.bincount(do_key, weights=duration_seconds,
                                      minlength=seconds.size)).astype(np.int64).reshape(dims)
        stats["rows_read"] += len(batch)
        stats["in_month_pickup"] += int(in_month.sum())
        stats["unresolved_pickup_clock"] += int((~pu_valid).sum())
        stats["retained_pickups"] += len(pu_key)
        stats["retained_dropoffs"] += len(do_key)
    print(service, month, stats["retained_pickups"], flush=True)
    return service, first_hour, pickups, dropoffs, seconds, stats


def adjacency(root, ids):
    with zipfile.ZipFile(root / "taxi_zones.zip") as archive:
        parts = {Path(name).suffix: archive.open(name) for name in archive.namelist()
                 if Path(name).name.lower().startswith("taxi_zones.") and Path(name).suffix in {".shp", ".shx", ".dbf"}}
        with shapefile.Reader(shp=parts[".shp"], shx=parts[".shx"], dbf=parts[".dbf"], encoding="latin1") as reader:
            geometries = {int(record.record.as_dict()["LocationID"]): make_valid(shape(record.shape.__geo_interface__))
                          for record in reader.iterShapeRecords()}
    polygons = [geometries[zone] for zone in ids]
    tree = STRtree(polygons)
    neighbors = [[] for _ in polygons]
    for a, b in zip(*tree.query(polygons, predicate="intersects")):
        if a < b and polygons[a].boundary.intersection(polygons[b].boundary).length > 1:
            neighbors[a].append(b)
            neighbors[b].append(a)
    edges = [(ids[a], ids[b]) for a, values in enumerate(neighbors) for b in values]
    return neighbors, pd.DataFrame(edges, columns=["zone_id", "neighbor_zone_id"])


def weather(root):
    frames = [pd.read_csv(root / f"weather_{year}.csv", dtype=str, low_memory=False)
              for year in (2022, 2023, 2024, 2025)]
    raw = pd.concat(frames, ignore_index=True)
    raw["observed_utc"] = pd.to_datetime(raw.DATE, utc=True).astype("datetime64[us, UTC]")
    temp = raw.TMP.str.split(",", expand=True)
    raw["temperature_c"] = pd.to_numeric(temp[0], errors="coerce").where(temp[0].ne("+9999") &
                               temp[1].isin(["0", "1", "4", "5"])) / 10
    wind = raw.WND.str.split(",", expand=True)
    raw["wind_speed_mps"] = pd.to_numeric(wind[3], errors="coerce").where(
        wind[3].ne("9999") & wind[4].isin(["0", "1", "4", "5"])) / 10
    visibility = raw.VIS.str.split(",", expand=True)
    raw["visibility_m"] = pd.to_numeric(visibility[0], errors="coerce").where(
        visibility[0].ne("999999") & visibility[1].isin(["0", "1", "4", "5"]))
    precip = []
    for column in ("AA1", "AA2", "AA3", "AA4"):
        if column not in raw:
            continue
        fields = raw[column].str.split(",", expand=True).reindex(columns=range(4))
        depth = pd.to_numeric(fields[1], errors="coerce")
        precip.append(depth.where(fields[0].eq("01") & depth.ne(9999) &
                                  fields[3].isin(["0", "1", "4", "5"])) / 10)
    raw["precipitation_mm"] = pd.concat(precip, axis=1).bfill(axis=1).iloc[:, 0]
    hour_frame = pd.DataFrame({"target_hour_utc": HOURS.tz_convert("UTC").as_unit("us")})
    for col in ("temperature_c", "precipitation_mm", "wind_speed_mps", "visibility_m"):
        readings = raw.dropna(subset=[col]).groupby("observed_utc", as_index=False)[col].median()
        readings = readings.rename(columns={"observed_utc": f"{col}_observed_utc"})
        hour_frame = pd.merge_asof(hour_frame, readings, left_on="target_hour_utc",
                                   right_on=f"{col}_observed_utc", allow_exact_matches=False,
                                   tolerance=pd.Timedelta(hours=3))
    hour_frame["precipitation_reported"] = hour_frame.precipitation_mm.notna()
    return hour_frame


def features_for_month(first, last, counts, available, neighbors, zones, wx, holidays):
    back = first - max(LAGS)
    hours = HOURS[first:last]
    n_zones = len(zones)
    size = last - first
    local = hours.tz_localize(None)
    columns = {
        "target_hour_utc": wx.target_hour_utc.iloc[first:last].repeat(n_zones).reset_index(drop=True),
        "target_hour_et": np.repeat(hours.strftime("%Y-%m-%d %H:%M:%S%z"), n_zones),
        "zone_id": np.tile(zones.LocationID.to_numpy(dtype=np.int16), size),
        "zone": np.tile(zones.Zone, size),
        "borough": np.tile(zones.Borough, size),
        "hour": np.repeat(local.hour.to_numpy(dtype=np.int8), n_zones),
        "day_of_week": np.repeat(local.dayofweek.to_numpy(dtype=np.int8), n_zones),
        "month": np.repeat(local.month.to_numpy(dtype=np.int8), n_zones),
        "is_federal_holiday": np.repeat(local.normalize().isin(holidays), n_zones),
        "data_role": np.repeat("development_2023" if local[0].year == 2023 else "final_test_2024", size * n_zones),
        "neighbor_count": np.tile(np.array(list(map(len, neighbors)), dtype=np.int8), size),
    }
    for name in wx.columns.drop("target_hour_utc"):
        columns[name] = wx[name].iloc[first:last].repeat(n_zones).reset_index(drop=True)

    def put(name, values):
        columns[name] = values.ravel().astype(np.float32)

    for service, (pickups, dropoffs, seconds) in counts.items():
        pick, drop, elapsed = [values[back:last].astype(np.float64)
                               for values in (pickups, dropoffs, seconds)]
        for data in (pick, drop, elapsed):
            data[~available[back:last]] = np.nan
        cutoff = first - back
        y = pick[cutoff:]
        put(f"{service}_target_pickups", y)
        put(f"{service}_target_log1p_pickups", np.log1p(y))
        for lag in LAGS:
            put(f"{service}_pickups_lag_{lag}h", pick[cutoff-lag:cutoff-lag+size])
        prior_pick = pd.DataFrame(pick).shift(1)
        rolling = {}
        for window in (3, 24, 168):
            rolling[window] = prior_pick.rolling(window).mean().to_numpy()[cutoff:]
            put(f"{service}_pickups_mean_{window}h", rolling[window])
        put(f"{service}_pickups_trend_3h_minus_24h", rolling[3] - rolling[24])
        lag_one = pick[cutoff-1:cutoff-1+size]
        nearby = np.full_like(lag_one, np.nan)
        for zone, adjacent in enumerate(neighbors):
            if adjacent:
                nearby[:, zone] = lag_one[:, adjacent].mean(axis=1)
        put(f"{service}_neighbor_pickups_mean_lag_1h", nearby)
        put(f"{service}_dropoffs_lag_1h", drop[cutoff-1:cutoff-1+size])
        trailing_drop = pd.DataFrame(drop).shift(1).rolling(3).sum().to_numpy()[cutoff:]
        trailing_seconds = pd.DataFrame(elapsed).shift(1).rolling(3).sum().to_numpy()[cutoff:]
        put(f"{service}_dropoffs_previous_3h", trailing_drop)
        put(f"{service}_duration_mean_previous_3h_minutes",
            np.divide(trailing_seconds, 60 * trailing_drop, out=np.full_like(trailing_drop, np.nan), where=trailing_drop > 0))
    return pd.DataFrame(columns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--services", nargs="+", choices=tuple(SERVICES), default=list(SERVICES))
    args = parser.parse_args()
    services = list(dict.fromkeys(args.services))
    args.output.mkdir(parents=True, exist_ok=True)
    zones = pd.read_csv(args.source / "taxi_zone_lookup.csv")
    zones = zones[zones.Borough.isin(["Manhattan", "Bronx", "Brooklyn", "Queens", "Staten Island"])].sort_values("LocationID")
    ids = zones.LocationID.to_numpy()
    inverse = np.full(ids.max() + 1, -1, dtype=np.int32)
    inverse[ids] = np.arange(len(ids))
    neighbors, edges = adjacency(args.source, ids)
    wx = weather(args.source)
    jobs = [(month, service) for month in MONTHS for service in services]
    counts = {service: tuple(np.zeros((len(HOURS), len(ids)), dtype=np.int64) for _ in range(3))
              for service in services}
    all_stats = []
    # Repeated local fall-back hours cannot be resolved from naive vendor timestamps.
    available = ~HOURS.tz_localize(None).duplicated(keep=False)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = pool.map(lambda job: summarize_month(args.source, *job, inverse, len(ids)), jobs)
        for service, first, *arrays, stats in results:
            last = min(first + len(arrays[0]), len(HOURS))
            for full, fragment in zip(counts[service], arrays):
                full[first:last] += fragment[:last-first]
            all_stats.append(stats)
    holidays = USFederalHolidayCalendar().holidays("2023-01-01", "2024-12-31")
    name = "taxi_zone_hour_features" if len(services) == len(SERVICES) else f"taxi_zone_hour_features_{services[0]}"
    output = args.output / f"{name}.parquet"
    writer = None
    previous_schema = None
    verification = []
    try:
        for month in MONTHS[1:]:
            first = HOURS.searchsorted(month.start_time.tz_localize(TZ))
            last = HOURS.searchsorted((month + 1).start_time.tz_localize(TZ))
            data = features_for_month(first, last, counts, available, neighbors, zones, wx, holidays)
            batch = pa.Table.from_pandas(data, preserve_index=False)
            if writer is None:
                previous_schema = batch.schema
                writer = pq.ParquetWriter(output.with_suffix(".tmp"), previous_schema, compression="zstd")
            writer.write_table(batch.cast(previous_schema))
            verification.append({"month": str(month), "rows": len(data),
                **{f"{s}_target_pickup_sum": int(data[f"{s}_target_pickups"].astype("float64").sum()) for s in services},
                **{f"{s}_missing_duration_share": data[f"{s}_duration_mean_previous_3h_minutes"].isna().mean() for s in services},
                "missing_temperature_share": data.temperature_c.isna().mean(),
                "missing_precipitation_share": data.precipitation_mm.isna().mean(),
                "missing_wind_share": data.wind_speed_mps.isna().mean(),
                "missing_visibility_share": data.visibility_m.isna().mean()})
    finally:
        if writer:
            writer.close()
    output.with_suffix(".tmp").replace(output)
    pd.DataFrame(all_stats).to_csv(args.output / "source_quality.csv", index=False)
    pd.DataFrame(verification).to_csv(args.output / "monthly_quality.csv", index=False)
    edges.to_csv(args.output / "zone_neighbors.csv", index=False)
    print(f"{sum(row['rows'] for row in verification):,} rows, {len(ids)} zones, {len(edges)} neighbor edges")


if __name__ == "__main__":
    main()
