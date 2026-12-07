# NYC taxi demand forecasting

IEOR 4525 data-preparation package. Predict the number of pickups in a New York City taxi zone during the next hour, separately for yellow taxis and high-volume for-hire vehicles (HVFHV).

## Use the prepared table

Find the table download and quality reports in the [data folder](data/). Then open `explore_features.ipynb` in Jupyter or Colab, or read selected columns with `pandas.read_parquet`. The notebook expects the downloaded file in its current directory or at the path you set in its first code cell.

The table covers all eligible TLC zones in NYC's five boroughs, hourly, from January 2023 through December 2024. December 2022 provides lag warm-up. Each row is keyed by `zone_id` and `target_hour_utc`. At time t, predict demand in [t, t+1 hour). A row's target count is the number of valid pickups in that interval. Both service families have separate targets and features in the same row.

Use 2023 for development. The suggested folds validate on July, August, September, October, and November in turn, using only the preceding 2023 months for training. Keep all of 2024 for the final chronological test. Exclude every column containing `_target_` from predictors for either service. For a single-service experiment, use only the corresponding service's historical features and the common covariates. For a mixed-source experiment, add the other service's historical features.

## Shared project notebook

Open [nyc_cars_project.ipynb](nyc_cars_project.ipynb) with the project's Python environment after installing `requirements.txt`. It reads `data/taxi_zone_hour_features.parquet` and has two sections:

1. **Data preprocessing and feature characteristics:** data definitions and descriptive statistics for 2023.
2. **Historical mean, linear regression, and Lasso:** model settings, input dimensions, formulas, and each model's training, testing, and plots in assignment order. The section ends with a combined comparison.

This part uses **all of 2023 for training and all of 2024 for testing**. Lasso is trained once per fixed alpha: `0.00001`, `0.0001`, `0.001`, `0.01`, `0.1`, `1.0`, and `10.0`. All settings are reported; no alpha is selected from the test results. The split, alpha list, and solver settings are placed at the start of Section 2. Team members can append later tasks below.

### Calling the baseline and linear models from later cells

The functions are defined inside the notebook. Run the shared setup/data cells and Section 2 settings/function-definition cells before calling them. Plots and tables remain direct notebook code. sklearn fits the models directly: encoding/scaling use sparse storage, OLS fits sparse inputs, and Lasso uses dense double-precision inputs with `precompute=True`. The dense matrix uses `copy_X=False` and is released before predictions are computed to avoid a second dense copy.

| Function | Purpose |
|---|---|
| `fit_baseline_linear_model(train_df, model_name, service="yellow", alpha=None, history_scope="own")` | Fit one specified model: `"historical_mean"` (global), `"zone_historical_mean"` (by zone), `"linear_regression"`, or `"lasso"`. Lasso requires one positive scalar alpha. |
| `predict_baseline_linear_model(model, frame, scale="log")` | Predict in input-row order without response columns. `scale="count"` returns `max(expm1(prediction), 0)`. |
| `evaluate_baseline_linear_model(model, evaluation_df, split_name="Test")` | Return `(scores, prediction_rows)`: log RMSE and keyed actual/predicted values. |

```python
model = fit_baseline_linear_model(train_df, "lasso", service="yellow", alpha=0.001)
scores, prediction_rows = evaluate_baseline_linear_model(model, test_df)
log_predictions = predict_baseline_linear_model(model, test_df)

zone_model = fit_baseline_linear_model(train_df, "zone_historical_mean", service="yellow")
zone_scores, zone_predictions = evaluate_baseline_linear_model(zone_model, test_df)
```

For Task 4, call the fitting function separately for each model and training fold; each call learns preprocessing only from that supplied frame. For Task 5, `service="hvfhv"` changes the label and `history_scope="both"` adds both services' historical predictors to OLS/Lasso. Historical mean predicts one global mean of the supplied training log labels per service for every test row; it uses no predictor columns or grouping. The additional `zone_historical_mean` fits a mean log label for each zone using the same training rows. It ignores weekday/hour, and an unseen zone falls back to the service's global training mean. Neither service's target columns enter predictors.

Evaluation uses only RMSE on log(1 + pickups), excludes missing labels, and requires later evaluation timestamps (`check_future=False` permits explicit in-sample diagnostics). Prediction rows include zone/hour keys, available location/calendar metadata, and actual/predicted log demand and counts. The input-feature section reports the encoded column count, `input_size`, and training `X.shape` for OLS/Lasso; global historical mean has `input_size=0`; zone historical mean uses only `zone_id` (`input_size=1`) as a lookup key. Both baselines remain in the results and comparison chart.

## Feature ablation

The [yellow taxi feature ablation](experiments/feature_ablation/) compares six feature groups across the five 2023 development folds using a fixed Ridge model. The folder contains the executable script, per-fold scores, and summary.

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

Downloads run sequentially by default. Press Ctrl+C to interrupt; completed files are kept and reused when you rerun `python download.py source`.

HVFHV byte-range requests also run sequentially within each file. HTTP 401, 403, and 404 stop the range download without repeating it or starting a full-file download. Other range/format failures can fall back to downloading the original official URL and extracting the required columns. If CloudFront returns `Request blocked`, wait before retrying and check access from the same network; changing the download code cannot guarantee that the server will grant access.

If a download fails with HTTP 403 (access denied), run `python download.py source --check` in the same terminal to identify the affected URLs without downloading the data. Check the reported URL and the terminal's proxy/VPN configuration. The script retries transient failures, but curl does not repeatedly retry HTTP 403. Download errors include the file name and URL; pending downloads are cancelled after a failure.

- NYC TLC trip data, dictionaries, and taxi-zone maps. https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
- NOAA Global Hourly Integrated Surface Database, Central Park station 72505394728. https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database
- Download URLs are listed in `source_manifest.csv`. Monthly coverage and counts are in `source_quality.csv` and `monthly_quality.csv`, and adjacency is in `zone_neighbors.csv`.
