"""Validate the model table, first-order lag identities and source-count reconciliation."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def verify(root):
    source = pd.read_csv(root / "source_quality.csv", dtype={"source_month": str})
    summary = pd.read_csv(root / "monthly_quality.csv", dtype={"month": str})
    edges = pd.read_csv(root / "zone_neighbors.csv")
    assert not edges.duplicated().any()
    edge_keys = set(edges.itertuples(index=False, name=None))
    assert all(a != b and (b, a) in edge_keys for a, b in edge_keys)
    neighbors = edges.groupby("zone_id").neighbor_zone_id.apply(list)
    candidates = sorted(root.glob("taxi_zone_hour_features*.parquet"))
    assert len(candidates) == 1, "Point the verifier at one build output directory"
    table = pq.ParquetFile(candidates[0])
    calendar = pd.date_range("2023-01-01", "2025-01-01", tz="America/New_York", freq="h", inclusive="left")
    lookback = {service: None for service in source.service.unique()}
    observed_hours = []
    assert table.num_row_groups == len(summary) == 24
    for i, metric in enumerate(summary.itertuples(index=False)):
        frame = table.read_row_group(i).to_pandas()
        assert len(frame) == metric.rows
        assert not frame.duplicated(["target_hour_utc", "zone_id"]).any()
        hours = pd.DatetimeIndex(frame.target_hour_utc.unique())
        observed_hours.extend(hours)
        assert frame.groupby("target_hour_utc").zone_id.nunique().eq(262).all()
        assert hours.tz_convert("America/New_York").strftime("%Y-%m").unique().tolist() == [metric.month]
        assert frame.loc[frame.neighbor_count.eq(0), frame.columns.str.contains("_neighbor_pickups_")].isna().all().all()
        for variable in ("temperature_c", "precipitation_mm", "wind_speed_mps", "visibility_m"):
            if variable not in frame.columns:
                continue
            observed = frame[f"{variable}_observed_utc"]
            valid = frame[variable].notna()
            assert observed.notna().equals(valid)
            age = frame.target_hour_utc[valid] - observed[valid]
            assert age.gt(pd.Timedelta(0)).all() and age.le(pd.Timedelta(hours=3)).all()
        for service in lookback:
            prefix = service + "_"
            counts = frame.pivot(index="target_hour_utc", columns="zone_id", values=prefix + "target_pickups")
            assert counts.isna().all(axis=1).sum() == (2 if metric.month.endswith("-11") else 0)
            assert counts.stack().dropna().ge(0).all()
            expected_total = source.loc[source.service.eq(service) &
                                        source.source_month.eq(metric.month), "retained_pickups"].item()
            actual_total = int(np.nansum(counts.to_numpy(), dtype=np.float64))
            assert actual_total == expected_total, (metric.month, service, actual_total, expected_total)
            assert actual_total == getattr(metric, f"{service}_target_pickup_sum")
            np.testing.assert_allclose(np.log1p(frame[prefix + "target_pickups"]),
                                       frame[prefix + "target_log1p_pickups"], rtol=1e-6)
            all_counts = pd.concat([lookback[service], counts]) if lookback[service] is not None else counts
            for lag in (1, 2, 3, 24, 168):
                expected = all_counts.shift(lag).loc[counts.index].to_numpy()
                actual = frame[prefix + f"pickups_lag_{lag}h"].to_numpy().reshape(counts.shape)
                start = lag if i == 0 else 0
                np.testing.assert_array_equal(actual[start:], expected[start:])
            for window in (3, 24, 168):
                expected = all_counts.shift(1).rolling(window).mean().loc[counts.index].to_numpy()
                actual = frame[prefix + f"pickups_mean_{window}h"].to_numpy().reshape(counts.shape)
                start = window if i == 0 else 0
                np.testing.assert_allclose(actual[start:], expected[start:], rtol=1e-6)
            for zone, nearby in neighbors.items():
                expected = all_counts[nearby].shift(1).loc[counts.index].mean(axis=1, skipna=False)
                actual = frame.loc[frame.zone_id.eq(zone), prefix + "neighbor_pickups_mean_lag_1h"]
                start = 1 if i == 0 else 0
                np.testing.assert_allclose(actual.iloc[start:], expected.iloc[start:], rtol=1e-6)
            lookback[service] = all_counts.tail(168)
    assert pd.DatetimeIndex(observed_hours).as_unit("us").equals(calendar.tz_convert("UTC").as_unit("us"))
    print(f"Verified {table.metadata.num_rows:,} rows, {len(observed_hours):,} hours and {table.metadata.num_columns} columns.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    verify(parser.parse_args().build)
