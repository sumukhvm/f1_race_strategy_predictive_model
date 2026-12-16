# Engineering acceptance criteria

## 1. Data and provenance

- Collect 2022-2024 training and 2025 pre-race inputs with no synthetic substitution.
- Account for every scheduled event; exclude unusable dry targets explicitly.
- Inspect missing practice, testing and weather features rather than treating zero as observed.
- Document that historical feeds are retrospective and may contain later corrections.
- Keep raw caches and version feature extraction independently of model choices.

## 2. Pace model

- Freeze candidate algorithms before looking at the final holdout.
- Keep all target columns and metadata outside predictors; fit preprocessing on training only.
- Select on 2023, evaluate on 2024, then refit on all three seasons.
- Report baseline-relative error, paired uncertainty and all holdout residuals.
- Inspect unusual races, missing-reference fallbacks and sensitivity to input availability.
- Do not repeatedly tune against 2024 and continue calling it untouched.

## 3. Strategy simulator

Implemented: dry one/two-stop grid, common random numbers, tyre-age reset, explicit assumptions and worst-case-regret alternatives.

Outstanding: calibrate event-specific pit loss; model tyre availability and compound assignments; validate degradation on held-out stints; model wet crossover and rivals. A terminal engine failure is retirement, not a recoverable pit strategy.

Compare observed pit timing and stint lengths on held-out races as descriptive checks. Historical results do not reveal the counterfactual result of an unchosen strategy, so do not claim a causal win from a replay alone. Validate the simulator separately from the pace model.

## 4. Computer vision

Existing OpenCV features are heuristic. A learned CV extension needs a licensed annotated dataset, train/validation/test separation by session, metrics for each task and explicit timestamps before the prediction cutoff. Do not list a trained CV model as delivered until those artifacts exist.

## 5. Product and release

Preserve the spacious dark editorial baseline and circuit interactions. Show race-calendar order, readable start compound, pit laps and distinct alternatives. Keep reduced-motion and keyboard access. Do not expose local paths, CSV NaN tokens or hidden synthetic substitutions.

Before publishing: tests pass, verified artifact audit passes, desktop/mobile interaction QA passes, and the model's evidence/limitations are displayed accurately. A deployment is separate from model validation.

## Completion rule

A successful training process completes only the training stage. The full project remains a research prototype until simulator validation, CV scope decisions and product QA above are evidenced. No claim of perfection or guaranteed racing benefit is appropriate.
