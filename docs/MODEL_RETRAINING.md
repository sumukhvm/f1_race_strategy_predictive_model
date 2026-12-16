# Verified Red Bull retraining

This workflow does not export, publish, or change the website. Verified exports reject incomplete or modified model artifacts.

## Run and resume

```sh
source .venv/bin/activate
python -u scripts/retrain_verified.py --wait-for-quota
```

Outputs are isolated in `reports/verified_redbull_2025/`; existing demo reports are preserved. `retraining_status.json` reports collection, quota waiting, training, completion, or the precise blocker. `quota_resume.json` persists the next allowed retry across process restarts. Keep the computer awake and the process running. Quota waits are at least 3,605 seconds after a limit response. Downloaded raw data and successful event features are cached.

## Target and cutoff

The target is the median accurate, green-flag, dry-compound race lap for VER in Red Bull. Pit-in/out laps, deleted laps, wet compounds and non-green track status are excluded. At least five valid race laps are required, so fully wet or very short races can be explicitly excluded. This is a conditional dry-pace model, not a prediction of total elapsed time including red flags or safety cars.

Training: 2022–2024. Inference: 2025, using practice no later than qualifying plus qualifying summaries. Inference never loads the race session. Qualifying weather observations are identified as observations, not forecasts of Sunday weather. No fabricated weather or CV observations are used. GPS/telemetry is not part of this version.

Practice uses the preferred usable session (FP2, otherwise FP3/FP1) before qualifying. It is not an aggregation of every practice lap. Preseason testing is optional when FastF1 supplies laps; the count of usable testing sessions is a feature. Tyre slopes use the correct `TyreLife` field, robust within-stint pairwise slopes, and median aggregation. They remain net pace-change proxies because tyre wear and fuel burn are confounded.

## Evaluation

- Fit preprocessing on training rows only; exclude all `target_*` fields from predictors.
- Predict the race-pace offset from qualifying pace, with a practice fallback when the qualifying feature is absent.
- Train candidate algorithms on 2022 and select using 2023 MAE: median-offset baseline, ridge (alpha 10), gradient boosting (configured trees/rate/depth, Huber loss, leaf minimum 3).
- Fit the selected algorithm on 2022–2023 and evaluate exactly once on 2024.
- Record each holdout prediction, MAE/RMSE/R2, the reference-offset baseline, and a bootstrap interval for holdout MAE.
- Report a paired bootstrap interval for baseline MAE improvement and feature missingness by split. This is exploratory with few race weekends, not a guarantee of generalisation.
- Refit the selected model on 2022–2024 for 2025 inference. A worse-than-baseline holdout is reported, never hidden.

The bootstrap interval describes evaluation uncertainty; it is not a confidence interval for each race prediction. A single-driver dataset has few independent race weekends. These results do not establish team-level championship performance.

When a row lacks qualifying pace, use its practice median before the training-derived global fallback. Such inputs are not equivalent in run conditions; inspect missingness and holdout residuals rather than assuming the fallback is equally reliable.

After completion, `python scripts/audit_model.py` checks required artifacts and hashes without loading executable model files. A passing audit confirms integrity, not accuracy or strategy effectiveness. Previously generated manifests that omit evaluation hashes require a new verified run.

## Strategy corrections

The candidate grid includes multiple one- and two-stop windows, plus the Monaco 2025 two-stop constraint. Tyre age resets on the first lap of the new stint. Common random numbers make candidate comparisons invariant to input ordering. Safety-car probability is interpreted per race, with sampled start and duration, rather than as a fresh independent lottery at every pit stop.

Strategies are ranked by expected race time plus 0.02 times their 10th–90th percentile spread. Fallbacks minimize worst-case scenario regret. The old ranker trained on scores it could already calculate; that redundant model has been removed. Win/points probabilities are unavailable without an independent validated rival model, and championship probabilities remain unavailable.

Fresh compound offsets (soft −0.5s, medium 0s, hard +0.4s), pit loss, degradation variability, safety-car duration and fuel/traffic/weather uncertainty multipliers are explicit research assumptions. Base race pace already includes normal tyre/fuel effects, so wear is centred against a fixed medium reference. Absolute race-time estimates remain approximate.

Weather perturbations describe sensitivity, not a wet-tyre crossover model. No wet-tyre, terminal engine-failure, tyre-inventory or complete event-regulation solver is claimed. Additional event-specific constraints must be checked before operational use.

## Artifacts

- `features_2022.csv` through `features_2025.csv`: independently sourced annual tables.
- `coverage.json`: all expected events, usable events and exclusion reasons.
- `training_features.csv`, `inference_features.csv`: exact model inputs.
- `pace_model.joblib`: fitted model and preprocessing.
- `validation_report.json`, `validation_predictions.csv`, `model_metrics.json`: evaluation evidence.
- `strategy_candidates_XX.csv`: all evaluated candidates and scenario scores for each race.
- `strategy_recommendations_2025.csv`: primary and alternative plans.
- `verified_manifest.json`: config, coverage, schema, file checksums and scope.

A `complete` status is written only after all requested seasons pass coverage/provenance checks and the model, evaluation and recommendations are written. Unexplained missing weekends block completion; known unusable dry data is explicitly disclosed.

## Regulation reference

The Monaco minimum of three tyre sets (and two dry compounds for a dry race) follows the [FIA 2025 Sporting Regulations, issue 4](https://api.fia.com/system/files/documents/fia_2025_formula_1_sporting_regulations_-_issue_4_-_2025-02-26.pdf). This limited constraint does not substitute for full event-specific regulation validation.
