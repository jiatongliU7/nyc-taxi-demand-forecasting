# NYC taxi demand forecasting

IEOR 4525 data-preparation package. Predict the number of pickups in a New York City taxi zone during the next hour, separately for yellow taxis and high-volume for-hire vehicles (HVFHV).

## Use the prepared table

Download `taxi_zone_hour_features.parquet` from the [v1.0.0 release](https://github.com/jiatongliU7/nyc-taxi-demand-forecasting/releases/tag/v1.0.0). Then open `explore_features.ipynb` in Jupyter or Colab, or read selected columns with `pandas.read_parquet`. The notebook expects the downloaded file in its current directory or at the path you set in its first code cell.

The table covers all eligible TLC zones in NYC's five boroughs, hourly, from January 2023 through December 2024. December 2022 provides lag warm-up. Each row is keyed by `zone_id` and `target_hour_utc`. At time t, predict demand in [t, t+1 hour). A row's target count is the number of valid pickups in that interval. Both service families have separate targets and features in the same row.

Use 2023 for development. The suggested folds validate on July, August, September, October, and November in turn, using only the preceding 2023 months for training. Keep all of 2024 for the final chronological test. Exclude every column containing `_target_` from predictors for either service. For a single-service experiment, use only the corresponding service's historical features and the common covariates. For a mixed-source experiment, add the other service's historical features.

## Features and assumptions

| Columns | Meaning |
|---|---|
| `zone_id`, `zone`, `borough` | NYC TLC zone ID, name and borough. |
| `target_hour_utc`, `target_hour_et`, `hour`, `day_of_week`, `month`, `is_federal_holiday` | UTC key, New York time with offset, local hour and calendar features, including observed US federal holidays. Monday is 0. |
| `*_pickups_lag_{1,2,3,24,168}h` | Observed counts 1–3 hours earlier for recent changes, plus 24-hour and 168-hour seasonal references. Lags refer to elapsed hours. |
| `*_pickups_mean_{3,24,168}h`, `*_pickups_trend_3h_minus_24h` | Trailing means through t−1. Three hours smooth short-term noise, while 24 and 168 hours summarize the recent daily and weekly demand levels. The trend is the 3-hour mean minus the 24-hour mean. |
| `*_neighbor_pickups_mean_lag_1h`, `neighbor_count` | Equal-weight prior-hour pickup mean across zones sharing a boundary longer than one foot. Isolated zones have an empty mean and zero neighbors. |
| `*_dropoffs_lag_1h`, `*_dropoffs_previous_3h` | Trips completed in the destination zone during the previous hour and previous three hours. Duration must be positive and at most six hours. |
| `*_duration_mean_previous_3h_minutes` | Average duration of eligible trips completed into the destination zone in the previous three hours. A three-hour window helps with sparse zones. Empty when no eligible trip completed. |
| `temperature_c`, `precipitation_mm`, `precipitation_reported`, `wind_speed_mps`, `visibility_m`, `*_observed_utc` | Latest quality-screened Central Park temperature, one-hour precipitation, wind speed, and visibility reports strictly before t, at most three hours old. Observation times support audit. Missing precipitation remains null because lack of a report is ambiguous. |
| `*_target_pickups`, `*_target_log1p_pickups` | Target count and log(1 + count). Service prefixes are `yellow` and `hvfhv`. |
| `data_role` | 2023 development or 2024 final test. Use as split metadata. |

Only trips with pickups in their source file's stated local month contribute. Pickup and drop-off counts use their corresponding location ID. Unknown zones and locations outside NYC are excluded from the relevant zone totals. Zero means no eligible trips were recorded in a covered zone-hour. NYC TLC vendor timestamps lack UTC offsets. The two occurrences of the fall-back hour in each year are kept as distinct UTC keys with unavailable targets and lag inputs. Spring-forward has no corresponding local hour. Weather features use historical observation time as the availability proxy. Taxi and weather inputs are retrospective records.

## Reproduce from public data

```sh
pip install -r requirements.txt
python download.py source
python prepare_taxi.py source build
python verify_taxi.py build
```

The download script caches the official yellow taxi files, required timestamp and zone columns from the official HVFHV files, NYC TLC zone lookup and map, and NOAA weather. Monthly files and weather inputs remain in the local source cache. GitHub shares the consolidated modeling table, diagnostics, code, and official source URLs.

- NYC TLC trip data, dictionaries, and taxi-zone maps. https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
- NOAA Global Hourly Integrated Surface Database, Central Park station 72505394728. https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database
- Download URLs are listed in `source_manifest.csv`. Monthly coverage and counts are in `source_quality.csv` and `monthly_quality.csv`, and adjacency is in `zone_neighbors.csv`.
