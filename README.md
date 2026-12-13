# NYC taxi demand forecasting

IEOR 4525 group project. The goal is to predict the number of pickups in each New York City taxi zone during the next hour, as log(1 + pickups), separately for yellow taxis and high-volume for-hire vehicles (HVFHV). The assignment is in `nyc_cars_project.pdf`.

## Data

Download `taxi_zone_hour_features.parquet` from the [v1.0.0 release](https://github.com/jiatongliU7/nyc-taxi-demand-forecasting/releases/tag/v1.0.0) and save it in `data/` (it is not tracked by git). `data/SHA256SUMS.txt` has its checksum.

The table has one row per zone and hour for 262 zones in the five boroughs, January 2023 to December 2024; December 2022 is used only for lag warm-up. Each row is keyed by `zone_id` and `target_hour_utc` and holds the targets and history features of both services. 2023 is used for development and all of 2024 for the final test. Columns containing `_target_` are never used as predictors.

## Files

| Path | Content |
|---|---|
| `nyc_cars_project.ipynb` | Shared modeling notebook (see below) |
| `nyc_cars_project.pdf` | Assignment |
| `data/` | Release link, checksums, source and monthly quality reports, zone neighbor pairs |
| `download.py`, `prepare_taxi.py`, `verify_taxi.py` | Rebuild and check the feature table from public data |
| `.github/workflows/build-data.yml` | Builds the table and publishes the release |
| `source_manifest.csv` | Official download URLs |
| `explore_features.ipynb` | Optional short example of reading the table (set `DATA` in its first code cell to `data/taxi_zone_hour_features.parquet`) |
| `experiments/feature_ablation/` | Yellow taxi feature ablation with Ridge on the five 2023 folds (script, per-fold scores, summary) |
| `results/task3/` | Saved Random Forest / XGBoost metrics, feature importance and the all-model test comparison |

## Run the code

1. Use Python 3.11 or 3.12 and install the packages:

   ```sh
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

   On macOS, XGBoost also needs OpenMP: `brew install libomp`.
2. Download `taxi_zone_hour_features.parquet` (192 MB) from the [v1.0.0 release](https://github.com/jiatongliU7/nyc-taxi-demand-forecasting/releases/tag/v1.0.0) and save it as `data/taxi_zone_hour_features.parquet`.
3. Open `nyc_cars_project.ipynb` with the repository root as the working directory and run all cells from the top. The notebook reads the data from `data/` relative to the working directory.

A full run takes roughly 1.5 hours on a laptop, mostly for the Random Forest fits. The full-data Lasso fits need about 6 GB of memory, so 16 GB of RAM is recommended. The saved notebook already contains all outputs, so the results can be read without rerunning it.

Optional steps are controlled by flags in the notebook:

| Flag | Default | Effect |
|---|---|---|
| `RUN_XGB_SENSITIVITY` | `True` | XGBoost hyperparameter sensitivity (Section 3) |
| `RUN_SCALING` | `True` | Accuracy, time and memory vs. training-set size (Section 4); the slowest optional step, about 15–20 minutes |
| `RUN_FEATURE_ABLATION` | `False` | Reruns `experiments/feature_ablation/feature_ablation.py`; the saved ablation results are shown in Section 2 |

## Notebook contents

1. **Data and features:** feature definitions and 2023 descriptive statistics.
2. **Historical mean, linear regression and Lasso:** train on 2023, test on 2024; Lasso with seven fixed alphas; yellow taxi feature ablation with Ridge on the five 2023 folds.
3. **Random Forest and XGBoost:** 250,000-row training sample, feature importance, and the XGBoost hyperparameter sensitivity experiment.
4. **Cross-validation and evaluation:** five expanding-window folds (validation July–November 2023), Lasso alpha selection, MAE/RMSE/MASE, errors by borough, hour, demand level and busy periods, time and memory, accuracy vs. training size, and the final 2024 test.
5. **Yellow taxi vs. ride-hail:** correlation between the two services, and Lasso/XGBoost with own, own + other, or other-only history (2024 test and the five folds), with breakdowns and feature importance.

Sections 3–5 reuse the setup and function cells of the earlier sections (`FeatureEncoder`, `SPLITS`, `run_model`), so the notebook should be run in order.

The own-service design contains 322 encoded features: 261 zone, 32 time, 5 weather, 11 history, and 13 availability indicators. Section 2 uses `CausalFeatureEncoder`: missing values are carried forward within each zone, and each row is scaled using predictor observations strictly before its timestamp. Sections 3–5 use `FeatureEncoder` with training-period median filling; their linear models retain the fixed training-period standardization. Both encoders represent precipitation availability with `precipitation_reported` and share the prior-hour pickup availability indicator with prior-hour drop-offs.

`fit_baseline_linear_model` fits one selected historical-mean, OLS, or Lasso model. `predict_baseline_linear_model` and `evaluate_baseline_linear_model` reuse the returned model. For a different predictor table, the regression fitting function accepts `feature_history=CausalFeatureHistory(frame)`, including the evaluation rows and their preceding predictor history. The notebook requires scikit-learn 1.7 or later for the configured linear-regression solver tolerance.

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

## Reproduce the data

```sh
pip install -r requirements.txt
python download.py source
python prepare_taxi.py source build
python verify_taxi.py build
```

Downloads are cached and reused. If a download fails with HTTP 403, `python download.py source --check` lists the affected URLs without downloading.

- NYC TLC trip data, dictionaries, and taxi-zone maps. https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
- NOAA Global Hourly Integrated Surface Database, Central Park station 72505394728. https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database
- Download URLs are listed in `source_manifest.csv`. Monthly coverage and counts are in `source_quality.csv` and `monthly_quality.csv`, and adjacency is in `zone_neighbors.csv`.
