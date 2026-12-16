# Evaluated research results

## Frozen pace evaluation

Real-data acquisition completed on 30 September 2026. The final model was selected on 2023 after fitting candidates on 2022, evaluated on 22 usable 2024 weekends, and refitted on all 65 usable 2022-2024 weekends for 2025 inference.

The median-offset baseline won selection: 2023 MAE was 1.249s, versus 1.528s for Ridge and 1.594s for gradient boosting. On the fixed 2024 holdout its MAE was 1.359s and RMSE 1.942s. Its 95% exploratory bootstrap interval for MAE was 0.841-1.969s. R2 of 0.964 largely reflects differences in lap time between circuits; it is not a percentage of predictions that are correct.

The largest error was Belgium (6.040s), which lacked usable dry qualifying laps and used the practice reference. This is a diagnostic observation, not proof that reference choice alone caused the error. Hungary, Japan, Spain and Monaco also exceeded 2.6s error. No algorithm was tuned using these holdout errors.

## Strategy calibration

The calibration uses cached Verstappen race laps. It fits compound estimates and circuit pit-loss estimates on 2022–2023, then compares them with the configured defaults on 2024. Each race weekend receives equal weight in the reported MAE. The tyre target is median within-stint lap-time change per lap of tyre age. It includes fuel burn and other race effects. Estimated slopes are floored at zero for use in the simulator. The pit-loss target is excess time across the pit-in and pit-out laps relative to nearby clean laps.

| Input benchmark | 2024 sample | Default MAE | Historical MAE | 2025 use |
| --- | ---: | ---: | ---: | --- |
| Net tyre pace change | 50 stints, 22 weekends | 0.098 s/lap of tyre age | 0.047 s/lap of tyre age | Refit on 2022–2024 and fill missing practice or qualifying estimates |
| Green-flag pit loss | 23 stops, 15 weekends | 4.070 s | 4.080 s | Keep the configured 21.5 s default |

The [export](../site/index.html) uses the calibrated run. Relative to the reviewed run below, the updated estimates and Qatar search changed 19 of 24 primary plans. Another candidate falls within one second of simulated expected time in 22 races. Qatar now considers each feasible pair of pit laps and ranks laps 7 and 32 first under the current assumptions. Prior use of each set still needs to be checked.

```sh
python scripts/calibrate_strategy.py
python scripts/review_verified.py --calibration reports/strategy_calibration/calibration.json --out-dir reports/calibrated_redbull_2025
python scripts/audit_model.py --reports-dir reports/calibrated_redbull_2025
python scripts/export_static_site.py --snapshot-dir reports/calibrated_redbull_2025 --out-dir site
python scripts/run_locked_dashboard.py --snapshot-dir reports/calibrated_redbull_2025 --port 8770
```

The input benchmark tests the timing estimates. It does not estimate the causal benefit of an unchosen strategy. The calibrated run includes the input benchmark, applied parameters, and per-race plans in the audited artifacts.

## Earlier reviewed strategy output

The original completed artifacts remain in `reports/verified_redbull_2025/`. The reviewed run in `reports/reviewed_redbull_2025/` uses the same saved pace model and unchanged holdout evidence. Strategy regeneration is separate from model training:

```sh
python scripts/review_verified.py --out-dir reports/reviewed_redbull_2025
python scripts/audit_model.py --reports-dir reports/reviewed_redbull_2025
python scripts/export_static_site.py --snapshot-dir reports/reviewed_redbull_2025 --out-dir site
python scripts/run_locked_dashboard.py --snapshot-dir reports/reviewed_redbull_2025 --port 8770
```

Choose a new empty output directory for subsequent reviews. Existing evidence is preserved.

Qatar 2025 candidates require at least two stops and no fresh-set stint over 25 laps, following [Pirelli's event preview](https://press.pirelli.com/another-desert-this-time-in-doha/). Prior laps on a tyre set also count, so without tyre-set inventory this is a necessary fresh-set constraint, not a full legality certificate. Monaco also requires two stops.

All 24 plans use an assumed degradation rate for at least one compound. Twelve have a nearby candidate within one simulated second. The dashboard displays these assumptions with the pit plan. Weather alternatives stay within dry-compound sensitivity; engine conservation is not a terminal-failure recovery model.

A uniform base-pace prediction is additive for every candidate in the current simulator. It changes absolute race-time estimates but does not determine the ranking of tyre and pit strategies. Rankings are driven by tyre, pit-loss and disruption assumptions. Improving pace MAE alone cannot establish better strategy decisions.

## Product verification

The exported dashboard uses all 24 real-data outputs in calendar order, with circuit maps, primary and alternative plans, stint timelines and the source of the tyre and pit-loss inputs. It identifies the selected baseline model accurately. Playwright smoke checks cover desktop/mobile overflow, circuit expansion, filtering, modal opening, Qatar stint lengths, alternative tabs, keyboard navigation and focus restoration.

Run browser checks against the local server with a locally installed Playwright package and Chrome:

```sh
node tests/browser/dashboard_smoke.cjs
```

If Playwright is outside Node's normal module path, set `DNF_PLAYWRIGHT_MODULE` to its package path. `DNF_DASHBOARD_URL` can point to a different local port. Screenshots are saved in `reports/browser_review/`.

## Remaining research

Evaluate the simulator on observed race sequences, improve pit-loss estimation with a larger sample and model tyre-set inventory, wet crossover and competitors. A learned CV extension needs annotated footage and a session-separated evaluation. Current model artifacts contain no observed CV features.

## 2024 recorded-plan replay

Run `python scripts/replay_strategy.py` after generating the cached calibration observations. The replay uses the saved pre-race pace predictions and the observed stint sequence, pit laps and completed distance for Verstappen. It compares simulator expected time with the sum of recorded lap times, including the start lap and pit laps. Safety-car sampling is disabled because this comparison is conditional on an observed green-flag race. Wear fallbacks for this comparison were fitted on 2022–2023 only. The pit-loss assumption was 21.5 s in all three variants.

| Model | Race-time MAE | Mean error (simulated minus actual) |
| --- | ---: | ---: |
| Predicted pace × race distance + fixed pit loss | 75.6 s | −63.6 s |
| Monte Carlo with original wear defaults | 65.1 s | −31.3 s |
| Monte Carlo with historical wear fallbacks | 62.6 s | −62.6 s |

| Grand Prix | Recorded pit laps | Recorded total (s) | Historical fallback simulation (s) | Error (s) |
| --- | --- | ---: | ---: | ---: |
| Emilia Romagna | 24 | 5,125.252 | 5,063.274 | −61.978 |
| Spain | 17, 44 | 5,300.227 | 5,226.413 | −73.814 |
| Netherlands | 27 | 5,468.415 | 5,465.305 | −3.110 |
| Italy | 22, 41 | 4,518.659 | 4,437.397 | −81.262 |
| Singapore | 29 | 6,073.516 | 5,922.664 | −150.852 |
| Las Vegas | 11, 27 | 4,942.551 | 4,937.824 | −4.727 |

Six of the 22 pace holdout races were eligible. The other 16 were excluded for missing lap times (8), non-green track status (6), or wet or unknown compounds (2), using the first failed check. The historical fallback beat the flat-pace baseline in four races and predicted too little elapsed time in all six. These numbers describe this observed-plan sample. They leave open how well the simulator handles disruptions or ranks unchosen plans. The comparison combines pace and strategy errors. Singapore also had a large error in the flat-pace baseline, so the total gap cannot be assigned to pit loss or tyre wear alone.

The per-race data, exclusions and summary are in `reports/strategy_replay_2024/`.

### Why the replay ran fast

Run `python scripts/replay_timing_diagnostics.py` after `python scripts/replay_strategy.py`. The script reloads the recorded laps and reconciles each timing error as predicted clean pace versus the recorded clean median, the difference between the recorded clean median and mean, the start-lap excess, the pit-lap excess and the simulated tyre adjustment. Observed pit-lap excess is measured against the race-wide clean median and also captures local pace and traffic effects.

For Singapore, the predicted reference pace was 95.011 s against a recorded clean median of 97.100 s, a 129.5 s shortfall across 62 laps. The observed start added 4.3 s above the clean median. The clean-lap mean added 16.3 s in total relative to repeating the median. The pit-in/out pair added 32.7 s versus the configured 21.5 s. The simulator's tyre and sampling adjustment added 10.5 s, offsetting part of those shortfalls. Together these terms reconcile the 150.9 s error.

The experimental timing correction adds a 4.408 s start allowance and 0.0557 s per race lap for the difference between the clean mean and the median. Both come from five eligible 2022–2023 replays. The circuit pace adjustment uses positive historical qualifying-to-race offsets and shrinks them toward the pooled median with the weight of two observations. The negative 2022 Singapore offset was excluded by this heuristic. All coefficients use pre-2024 data. The design was informed by inspecting 2024 errors, so the result is a retrospective diagnostic and requires fresh validation before release. The adjustments add the same time to all plans within a race and therefore do not change strategy ranking.

| Variant | MAE | Mean signed error |
| --- | ---: | ---: |
| Calibrated simulator before correction | 62.6 s | −62.6 s |
| Add start and clean-mean allowances | 57.4 s | −54.8 s |
| Also adjust qualifying offset by circuit | 48.0 s | −39.3 s |

| Grand Prix | Before error (s) | After error (s) |
| --- | ---: | ---: |
| Emilia Romagna | −62.0 | −118.1 |
| Spain | −73.8 | +13.8 |
| Netherlands | −3.1 | +12.0 |
| Italy | −81.3 | −66.8 |
| Singapore | −150.9 | −76.9 |
| Las Vegas | −4.7 | +0.2 |

Negative error means the simulator was too fast. Emilia Romagna had only one positive historical circuit offset and the adjustment pulled its pace estimate too low. The pit-loss configuration is unchanged because the previous held-out pit-loss benchmark did not support replacing it. Detailed results are in `reports/strategy_replay_2024/timing_diagnostics.csv`.

### Fresh 2025 check and the Imola guard

The original timing correction and the guarded variant were specified before scoring 2025 race outcomes. All coefficients and wear fallbacks use 2022–2023 data. For both variants, the guard comparison uses the same uncorrected pooled pace, simulator, recorded pit laps and tyre sequences. The guard applies a circuit adjustment only when at least two earlier editions supply a positive qualifying-to-race offset. Otherwise it retains the original pooled pace and applies only the start and clean-mean allowances.

The sole Imola input was the 2022 offset of 1.792 s/lap. It pulled the 2024 pace estimate from 80.077 to 79.060 s/lap. Keeping pooled pace reduced the Imola 2024 error from 118.1 s with the original correction to 54.1 s with the guard. The pre-correction error was 62.0 s. Imola 2025 had non-green flag laps, so the same dry green-flag policy excluded it.

FastF1 did not return the 2025 race laps. The check uses the [TracingInsights 2025 archive](https://huggingface.co/buckets/tracinginsights/2025/tree), verifies the recorded stint and pit transitions, and checks that Verstappen's recorded distance matches the scheduled distance. All 24 rounds were screened. Of those, 3 qualified, 16 had non-green status, 4 had wet or unknown compounds and 1 had insufficient lap records.

| Timing variant | 2024 diagnostic MAE (6 races) | Fresh 2025 MAE (3 races) |
| --- | ---: | ---: |
| Uncorrected | 62.6 s | 80.0 s |
| Start and clean-mean allowances only | 57.4 s | 75.5 s |
| Original correction | 48.0 s | 74.0 s |
| Circuit adjustment requires two prior editions | 48.7 s | 51.2 s |

The guard prevented the original correction from overestimating Japan by 73.3 s. The guarded prediction was 4.9 s slow against 2.5 s fast without any correction. Hungary and Abu Dhabi improved, but the guarded replay still underestimated both durations by over a minute. This is a small fresh sample and the dashboard continues to use the existing release.

```sh
python scripts/validate_timing_correction.py --out-dir reports/fresh_timing_validation
python scripts/validate_timing_correction.py --offline --out-dir reports/fresh_timing_validation
```

### Hungary and Abu Dhabi timing investigation

The simulator starts from predicted clean race pace, then adds each plan's tyre cost and subtracts wear for a hypothetical two-equal-stint medium-tyre reference. Previously, weekend practice wear fed both the proposed plan and that reference. Hungary and Abu Dhabi had medium wear estimates of 0.0601 and 0.0910 s per lap of tyre age. This inflated the reference even though Verstappen covered 53 of 70 laps on hards in Hungary and 35 of 58 in Abu Dhabi. Subtracting the inflated reference lowered simulated time.

The replay now tests a reference fixed at 0.00498 s per lap of tyre age, the median medium fallback from 2022–2023. Practice wear still affects the laps actually run on each compound. The rerun uses the same tyre sequences, pit laps, pace correction and random seed as the guarded comparison.

| 2025 race | Guarded error | Fixed-reference error |
| --- | ---: | ---: |
| Japan | +4.9 s | +4.9 s |
| Hungary | −77.3 s | −11.6 s |
| Abu Dhabi | −71.4 s | −1.5 s |
| Mean absolute error | 51.2 s | 6.0 s |

Negative error means the simulator ran fast. Even with the guarded pace correction, the clean-pace component was about 27.9 s fast in Hungary and 23.0 s fast in Abu Dhabi across the race distance. The fixed-reference change adds 65.7 and 69.9 s to their simulations. This near-agreement is for total elapsed time. Individual errors can still cancel. For example, the old model assumed 43.0 s of pit loss in Hungary against 39.5 s of observed pit in/out excess relative to the clean median.

The design was informed by the same three 2025 outcomes. Treat the 6.0 s error as a diagnostic rerun. The dashboard still uses the existing release and this change has not established better strategy rankings. The cached command above regenerates the per-race component CSV and summary.

### Fresh check of the fixed tyre-wear reference

The three races used to diagnose the reference change (Japan, Hungary and Abu Dhabi) were excluded. The other 21 archived Verstappen races were screened for complete dry tyre sequences at scheduled distance and at least 20 green, non-pit laps after lap 1. This yielded 778 paired laps from 15 races. Tyre age advances on every lap of the recorded stint, including laps omitted from timing comparisons. Both versions use the same guarded pace, tyre wear and recorded stints. Only the medium reference changes to the frozen 2022–2023 value of 0.00498 s per lap of tyre age. This compares totals over matched clean laps.

| Reference | MAE over race clean-lap totals | Mean signed error |
| --- | ---: | ---: |
| Weekend medium wear | 117.4 s | +55.4 s |
| Fixed historical medium wear | 110.4 s | +68.0 s |

Six races improved, three worsened, and six were unchanged. Spain improved from 141.7 s to 55.0 s absolute error. Canada worsened from 35.3 s to 69.0 s. Las Vegas was about 843 s slow even with the fixed reference. With no usable qualifying value, its pace input used a 109.254 s practice median plus the pooled race adjustment. Its matched actual laps averaged about 95.2 s. The primary comparison includes Las Vegas. Removing it as a sensitivity check gives 65.4 s before and 58.1 s after.

The smaller improvement and higher signed bias on this broader sample support continued evaluation before release. The matched-lap score measures timing under the observed plan. It does not establish strategy ranking or full elapsed race-time accuracy.

```sh
python scripts/validate_timing_correction.py --offline --fresh-green-laps --out-dir reports/fresh_timing_validation
```

### Las Vegas and Canada pace diagnostics

This rerun uses the same 778 matched laps across 15 races. Las Vegas had no usable dry qualifying input. The fallback took the median practice lap (109.254 s) and added a qualifying-to-race offset, yielding about 114.64 s before tyre effects. The recorded matched laps averaged 95.21 s. Using its best eligible practice lap (94.105 s) and a practice-to-race offset fitted on 2022–2023 produces a 97.06 s pace input. The circuit offset is shrunk toward the pooled median with the weight of one observation.

Canada had valid qualifying but zero positive historical qualifying offsets in the frozen 2022–2023 fit. The pooled qualifying offset was already too slow for the matched laps. Holding the tyre reference fixed reduced the wear subtraction and added 33.7 s, which increased the error from 35.3 to 69.0 s. Testing practice pace when qualifying circuit history is sparse and practice history has at least two editions reduced the error to 48.6 s. This broader rule also changed Singapore's error from 103.1 s fast to 179.3 s slow.

| Variant | Matched-total MAE | Mean signed error |
| --- | ---: | ---: |
| Weekend wear reference | 117.4 s | +55.4 s |
| Fixed wear reference | 110.4 s | +68.0 s |
| Fixed wear and practice pace when qualifying is missing | 60.0 s | +17.6 s |
| Fixed wear and practice pace also with sparse qualifying history | 63.7 s | +35.1 s |

The missing-qualifying rule affected only Las Vegas in this sample and reduced its absolute error from 842.6 to 86.4 s. Canada retains the 69.0 s error under this narrower rule. These are diagnostic variants developed after inspecting the same 2025 races. The dashboard still uses the existing model.

```sh
python scripts/validate_timing_correction.py --offline --fresh-green-laps --practice-pace-fix --out-dir reports/fresh_timing_validation
```

### Canada pace cap and unused 2026 fallback test

The Canada diagnostic keeps the fixed wear reference. With a qualifying lap available, it caps pooled pace at the practice-based estimate only when there are fewer than two positive circuit qualifying offsets, at least two historical circuit practice offsets, and the practice estimate is faster. Singapore's practice estimate is slower, so its qualifying-based pace is preserved. The historical fit uses 2022–2023 only.

| 2025 matched-lap error | Missing-qualifying fallback only | Also apply the practice cap |
| --- | ---: | ---: |
| Canada | 69.0 s | 48.6 s |
| Singapore | 103.1 s | 103.1 s |
| Las Vegas | 86.4 s | 86.4 s |
| All 15 races (mean absolute error) | 60.0 s | 58.6 s |

The Canada cap was designed after seeing the 2025 errors. The separate 2026 test freezes the narrower Las Vegas rule and compares old practice median plus pooled qualifying offset against best eligible practice lap plus historical practice offset. The target is Verstappen's median clean, dry, green-flag lap time after lap 1. The test uses archived timing from 20 circuits shared with 2025. Monaco and the Netherlands lacked enough eligible race or practice laps. The rule naturally triggered at Australia and São Paulo. The other 16 are a deliberate missing-data stress test with qualifying hidden in both arms. The cross-season test measures pace input error in seconds per lap and does not model pit stops or rank strategies.

| 2026 test | Races | Before MAE | After MAE |
| --- | ---: | ---: | ---: |
| No usable qualifying | 2 | 5.348 s/lap | 0.443 s/lap |
| Qualifying deliberately hidden | 16 | 5.968 s/lap | 1.193 s/lap |

Source: [TracingInsights 2026 timing archive](https://huggingface.co/buckets/tracinginsights/2026/tree). The 2025 cap and the frozen 2026 fallback checks are available in the replay tooling. Neither changes the deployed dashboard.

```sh
python scripts/validate_timing_correction.py --offline --fresh-green-laps --practice-pace-fix --out-dir reports/fresh_timing_validation
python scripts/test_practice_fallback_2026.py
python scripts/test_practice_fallback_2026.py --offline
```
