# Person 1 · Data preparation and feature ablation

Prepare and share the hourly NYC TLC feature table. Then measure how much six feature families contribute to yellow-taxi pickup forecasting by dropping one family at a time and refitting the same Ridge regression.

## Experiment

- Target is log(1 + pickups) in the forecast hour.
- Train on expanding 2023 windows and validate in July, August, September, October, and November. The final 2024 test period is outside this study.
- Sample 100,000 rows from each training window with seed 4525, using the same sample across feature configurations in that fold. Evaluate on every available validation target.
- Use Ridge with alpha 1.0 throughout. Fit one-hot encoding, median imputation with missingness indicators, and numeric standardization on the training sample only.
- Compute validation MAE and RMSE on the log scale. MASE uses the 168-hour seasonal naive baseline and only rows where that baseline exists.
- Subtract the all-feature score in the same fold from each reduced model's score. Positive differences mean the reduced model had higher error. Results quantify the incremental value of each group with the other groups available to this model.

## Reproduce

Place the [published feature table](https://github.com/jiatongliU7/nyc-taxi-demand-forecasting/releases/tag/v1.0.0) in `data/` and run from the repository root:

```sh
pip install -r requirements.txt
python experiments/feature_ablation/feature_ablation.py data/taxi_zone_hour_features.parquet experiments/feature_ablation
```

The script writes a per-fold CSV and a summary with equal weight across folds. Pass `--service hvfhv` to run the same protocol for high-volume for-hire rides.

## Results

The [summary](yellow_ablation_summary.csv) and [per-fold scores](yellow_ablation_by_fold.csv) use the verified v1.0.0 feature table. Removing location produced the largest average error increase (+0.1877 MAE and +0.2370 RMSE). Removing calendar reduced MAE and increased RMSE. Weather removal changed both metrics by less than 0.0005. The full model averaged 1.26 MASE relative to the weekly seasonal baseline. Results are specific to yellow taxis and the fixed Ridge configuration.
