"""Measure grouped feature ablation on the team's five chronological development folds."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TZ = "America/New_York"
SEED = 4525
MAX_TRAIN = 100_000
CATEGORICAL = ["zone_id", "borough", "hour", "day_of_week", "month", "is_federal_holiday"]


def run(source, output, service):
    p = service + "_"
    target = p + "target_log1p_pickups"
    seasonal = p + "pickups_lag_168h"
    groups = {
        "location": ["zone_id", "borough"],
        "calendar": ["hour", "day_of_week", "month", "is_federal_holiday"],
        "pickup_history": [
            *[p + f"pickups_lag_{h}h" for h in (1, 2, 3, 24, 168)],
            *[p + f"pickups_mean_{h}h" for h in (3, 24, 168)],
            p + "pickups_trend_3h_minus_24h",
        ],
        "nearby_demand": ["neighbor_count", p + "neighbor_pickups_mean_lag_1h"],
        "dropoffs_duration": [p + "dropoffs_lag_1h", p + "dropoffs_previous_3h",
                              p + "duration_mean_previous_3h_minutes"],
        "weather": ["temperature_c", "precipitation_mm", "precipitation_reported",
                    "wind_speed_mps", "visibility_m"],
    }
    columns = [column for group in groups.values() for column in group]
    start = pd.Timestamp("2023-01-01", tz=TZ).tz_convert("UTC")
    end = pd.Timestamp("2023-12-01", tz=TZ).tz_convert("UTC")
    frame = pq.read_table(source, columns=["target_hour_utc", target, *columns],
                          filters=[("target_hour_utc", ">=", start),
                                   ("target_hour_utc", "<", end)]).to_pandas().dropna(subset=[target])
    times = frame.target_hour_utc
    rows = []
    for month in range(7, 12):
        left = pd.Timestamp(year=2023, month=month, day=1, tz=TZ).tz_convert("UTC")
        right = pd.Timestamp(year=2023, month=month + 1, day=1, tz=TZ).tz_convert("UTC")
        train = frame.loc[times.lt(left)].sample(n=min(MAX_TRAIN, times.lt(left).sum()), random_state=SEED)
        valid = frame.loc[times.ge(left) & times.lt(right)]
        assert train.target_hour_utc.max() < valid.target_hour_utc.min()
        y = valid[target].to_numpy(dtype=np.float64)
        known = valid[seasonal].notna().to_numpy()
        scale = np.abs(y[known] - np.log1p(valid.loc[known, seasonal].to_numpy(dtype=np.float64))).mean()
        for removed in ("none", *groups):
            features = [name for name in columns if name not in groups.get(removed, ())]
            categorical = [name for name in features if name in CATEGORICAL]
            numeric = [name for name in features if name not in CATEGORICAL]
            preprocessor = ColumnTransformer([
                ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
                ("numbers", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                          StandardScaler()), numeric),
            ], sparse_threshold=1.0)
            model = make_pipeline(preprocessor, Ridge(alpha=1.0, solver="lsqr"))
            model.fit(train[features], train[target])
            error = model.predict(valid[features]) - y
            rows.append(dict(fold=f"2023-{month:02}", removed=removed,
                             train_rows=len(train), validation_rows=len(valid),
                             mae=np.abs(error).mean(), rmse=np.sqrt(np.mean(error**2)),
                             mase=np.abs(error[known]).mean() / scale))
        print(f"Completed 2023-{month:02}: {len(valid):,} validation rows", flush=True)
    result = pd.DataFrame(rows)
    metrics = ["mae", "rmse", "mase"]
    baseline = result[result.removed.eq("none")].set_index("fold")[metrics]
    for metric in metrics:
        result[f"delta_{metric}"] = result[metric] - result.fold.map(baseline[metric])
    summary = result.groupby("removed", sort=False)[metrics + [f"delta_{m}" for m in metrics]].mean()
    summary["folds_mae_worse"] = result.groupby("removed", sort=False).delta_mae.apply(lambda x: x.gt(0).sum())
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / f"{service}_ablation_by_fold.csv", index=False)
    summary.to_csv(output / f"{service}_ablation_summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--service", choices=("yellow", "hvfhv"), default="yellow")
    args = parser.parse_args()
    run(args.parquet, args.output, args.service)
