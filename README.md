# DNF: F1 Race Strategy Research Lab

A reproducible **Red Bull / Max Verstappen 2025** research project combining pre-race pace modelling, dry-race strategy simulation and an interactive circuit dashboard.

**Status:** the audited real-data run is complete and the checked-in dashboard contains plans for all 24 races. The 2024 holdout pace error was **1.36 s/lap** over 22 races. A simple qualifying-to-race adjustment won model selection. The latest practice fallback improved on two 2026 races with naturally missing qualifying data and 16 with qualifying deliberately hidden.

See the [research results](docs/RESEARCH_RESULTS.md) and the [published evaluation summaries](docs/evidence/). The dashboard uses the calibrated 2025 research run. New timing corrections are available through the replay scripts.

## What Remains

- Test the Canada pace cap on new race data and broaden the natural missing-qualifying sample.
- Validate how the simulator compares alternative strategies. Current replay checks measure timing for observed plans.
- Model traffic after pit stops, available tyre sets, wet crossover and rival strategies before estimating race outcomes. A learned CV component needs annotated footage and a separate evaluation.

## What Actually Runs

1. FastF1 provides historical session laps and qualifying weather observations.
2. Clean practice and qualifying summaries form pre-race inputs; historical race laps supply the target only.
3. Candidate models predict median clean, dry, green-flag race pace relative to pre-race pace.
4. Algorithms are selected on 2023 after fitting on 2022; 2024 is the untouched evaluation season. The selected model is then refitted on 2022-2024 for 2025 inference.
5. A Monte Carlo simulator compares one- and two-stop dry tyre plans under explicit assumptions, with alternatives ranked by scenario regret.
6. The dashboard presents primary and fallback plans, pit windows and circuit maps.

This is a retrospective 2025 experiment built from historical downloads, not a forecast archived before those races. Features exclude race results, but historical feeds may include later corrections.

## What Is Not Claimed

- No calibrated win, points or championship probabilities.
- No measured fuel loads, GPS model, opponent model or causal estimate of positions gained.
- Weather inputs are qualifying observations, not archived Sunday forecasts.
- Tyre slopes mix wear, fuel burn, traffic and run programme effects.
- Video features are optional heuristic OpenCV outputs, not a validated learned CV system.
- Wet-tyre crossover, available tyre sets and complete event-specific rules are not solved.
- Simulator time percentiles are conditional simulation outcomes, not calibrated forecast intervals.

## Setup (macOS / zsh)

Requires Python 3.10 or newer. Use an installed supported Python, not macOS system Python 3.9.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest
```

## Verified Real-Data Workflow

```sh
python -u scripts/retrain_verified.py --wait-for-quota
python scripts/audit_model.py
```

Outputs are isolated under `reports/verified_redbull_2025/`. The runner resumes from cached successful event features and respects the FastF1 quota. Do not clear the cache or repeatedly restart to bypass a quota. Keep the process running and the Mac awake if waiting for reset.

The audit exits nonzero for an incomplete or modified run. Passing confirms saved-artifact integrity, **not** strategy effectiveness. Review MAE, RMSE, baseline comparison, missing features, holdout predictions and exclusions together. No publication gate should demand a flattering result; a baseline beating a more complex algorithm is a valid finding.

See [research results and calibration](docs/RESEARCH_RESULTS.md), [retraining methodology](docs/MODEL_RETRAINING.md) and [engineering acceptance criteria](docs/BUILD_ACCEPTANCE.md). The static site currently uses the calibrated 2025 strategy export.

## Preview and Export

Preview the checked-in export from the repository root without downloading race data:

```sh
python3 -m http.server 8765 --bind 127.0.0.1 --directory site
```

Open `http://localhost:8765`. To regenerate the calibrated dashboard, follow the [calibration and export workflow](docs/RESEARCH_RESULTS.md#strategy-calibration). To inspect the underlying verified run directly:

```sh
python scripts/run_locked_dashboard.py --snapshot-dir reports/verified_redbull_2025 --port 8765
```

An incomplete verified run is rejected instead of silently mixing old report files. The existing Vercel workflow uses `site/`.

For an explicitly synthetic, offline engineering demonstration:

```sh
python scripts/run_demo.py
```

Demo output must never be cited as real-world accuracy.

## Evidence Files

- `coverage.json`: expected, usable and excluded events with reasons.
- `training_features.csv`, `inference_features.csv`: actual model inputs.
- `validation_predictions.csv`: each holdout prediction and its baseline.
- `model_metrics.json`, `validation_report.json`: error metrics, paired bootstrap baseline comparison, missingness and selection protocol.
- `pace_model.joblib`: final refitted model; load only trusted local artifacts.
- `strategy_candidates_*.csv`: evaluated plans and sensitivity scenarios.
- `strategy_recommendations_2025.csv`: primary and alternative plans.
- `verified_manifest.json`: artifact hashes, configuration and dependency versions.
- `retraining_status.json`: last recorded state, not a process heartbeat.

## Structure

`data/` ingestion; `features/` leakage-safe preparation; `models/` pace regression and evidence audit; `strategy/` simulation; `dashboard/` maintained HTML template and circuit geometry; `scripts/` executable workflows; `tests/` offline regression checks.

Circuit outlines include MIT-licensed geometry attribution in `docs/licenses/`. This project is independent research, not official Red Bull or Formula 1 tooling.
