# September 2026 upgrade

The UI uses the existing Python dashboard and static Vercel export. Its template now lives in `src/f1_strategy_lab/dashboard/index.html`, packaged with the Python module. No Node framework migration is required.

## Data provenance

The checked-in reports declare synthetic training and inference. The training CSV contains McLaren/Norris synthetic rows, while strategy outputs declare Red Bull/Verstappen. These artifacts are unsuitable evidence of a real Red Bull model. Existing files are preserved for reproducibility and the website labels them as demonstrations. Generic Round_XX outputs are shown against the 2025 calendar for navigation, with a clear warning that these are not circuit-specific predictions. Their simulation length is 58 laps.

## Model corrections

- Exclude all `target_*` outcome fields from pre-race features.
- Preserve missing values until preprocessing is fitted on training rows; missing inference features remain missing rather than being replaced with zeros.
- Hold out the latest year for multi-season training. A single-year dataset still uses a seeded random holdout.
- Report a median-predictor baseline MAE alongside MAE, RMSE and R2.
- Refit the deployment model on all supplied rows only after holdout evaluation.
- Rank strategy candidates by negative expected race time minus 0.02 times the 10th–90th percentile spread, rather than uncalibrated simulated points.
- Reset tyre age on the lap after the pit stop, when the new compound becomes active.

The fallback ranker remains a surrogate for simulator-generated scores. It does not learn real incident outcomes. Existing race probability fields remain legacy outputs, but are not shown in the redesigned UI. New championship outputs explicitly return unavailable probabilities rather than transforming unrelated scores into title claims.

## Retraining

Run from the project root with the existing virtual environment:

```sh
source .venv/bin/activate
python scripts/run_realdata_locked.py --config configs/redbull_2025.yaml
```

This command disables synthetic dataset fallback, but weather and CV features can still be defaults. Inspect training-year coverage: ingestion can return partial training data after rate limiting. The lock validates target-season round coverage, not full training coverage. Preserve the FastF1 cache and rerun after quota reset when needed.

Review the newly generated `training_features.csv`, model metrics and provenance before publishing. Use the exact new snapshot path printed by the strict runner:

```sh
python scripts/export_static_site.py --snapshot-dir reports/locks/ACTUAL_SNAPSHOT_NAME --out-dir site
```

The homepage intentionally does not present old metrics as validated performance. Add measured performance only after verified real-data retraining and a provenance-aware metrics contract.

## Remaining research work

- Replace the forecast-only historical-weather request with a time-appropriate source. For retrospective evaluation use forecasts available at the prediction cutoff, not realized future weather.
- Validate degradation per stint and account for fuel burn, traffic and pit laps. Fuel remains an indirect proxy.
- Add actual GPS/telemetry inputs if needed; current session loading disables telemetry.
- Collect and validate video features; current OpenCV contour, sharpness and reflection measures are experimental heuristics, not a trained grip estimator.
- Add intermediate/wet compounds, tyre inventory, circuit-specific pit loss, event rules and independent rival models before claiming race-optimal decisions or calibrated win probabilities.
- Improve the limited pit-lap candidate grid and evaluate strategies against actual race outcomes with walk-forward backtests.

## Interface

Semantic navigation, calendar-order search, pit-stop and tyre filters, accessible modal dialogs, keyboard-operated alternative tabs, explicit loading/error/empty states and reduced-motion support are included. The explorer inspects saved outputs; it does not pretend a static Vercel page executes the Python model.
