"""Diagnose and retest the recorded-plan replay using pre-holdout timing."""

import argparse
import json
from pathlib import Path

import fastf1
import pandas as pd

from replay_strategy import _load_session, audit_run, load_config, recorded_plan, setup_fastf1_cache


def timing_components(laps, pits):
    seconds = laps.set_index("LapNumber").LapTime.dt.total_seconds()
    pit_laps = {lap for pit in pits for lap in (pit, pit + 1)}
    clean = seconds.drop(index={1} | pit_laps)
    reference = clean.median()
    return {
        "clean_median_sec": reference,
        "mean_vs_median_sec": (clean - reference).sum(),
        "start_excess_sec": seconds.loc[1] - reference if 1 not in pit_laps else 0.0,
        "pit_excess_sec": (seconds.loc[sorted(pit_laps)] - reference).sum(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("reports/verified_redbull_2025"))
    parser.add_argument("--replay", type=Path, default=Path("reports/strategy_replay_2024"))
    args = parser.parse_args()
    if not audit_run(args.source)["artifact_integrity_passed"]:
        raise ValueError("Source run failed integrity audit")
    config = load_config("configs/redbull_2025.yaml")
    setup_fastf1_cache(config.paths.fastf1_cache)
    fastf1.Cache.offline_mode(True)
    fastf1.set_log_level("ERROR")
    features = pd.read_csv(args.source / "training_features.csv")
    past = features[features.year.isin([2022, 2023])].copy()
    past["offset"] = past.target_race_pace - past.quali_best_lap_sec
    # A non-positive offset is a poor reference for comparable dry qualifying pace.
    comparable = past[past.offset.gt(0)]
    pooled_offset = comparable.offset.median()
    by_event = comparable.groupby("event_name").offset.agg(["sum", "count"])
    offsets = (by_event["sum"] + 2 * pooled_offset) / (by_event["count"] + 2)

    history = []
    for row in past.itertuples():
        session = _load_session(row.year, row.event_name, "R")
        try:
            result = session.results.loc[session.results.Abbreviation.eq(row.driver)].iloc[0]
            if result.Status != "Finished":
                continue
            plan, laps = recorded_plan(session.laps, row.driver)
        except (ValueError, IndexError, fastf1.exceptions.DataNotLoadedError):
            continue
        parts = timing_components(laps, plan.pit_laps)
        history.append({"year": row.year, "event_name": row.event_name, **parts,
                        "mean_uplift_per_lap": parts["mean_vs_median_sec"] / len(laps)})
    history = pd.DataFrame(history)
    if history.empty:
        raise ValueError("No eligible historical timing observations")
    start_allowance = history.start_excess_sec.median()
    mean_uplift = history.mean_uplift_per_lap.median()
    replays = pd.read_csv(args.replay / "race_timings.csv")
    before = replays[replays.variant.eq("historical_fallback")]
    scored = before.merge(features[features.year.eq(2024)], on="event_name", validate="one_to_one")
    diagnoses = []
    for row in scored.itertuples():
        session = _load_session(2024, row.event_name, "R")
        plan, laps = recorded_plan(session.laps, row.driver)
        actual = laps.LapTime.dt.total_seconds().sum()
        if len(laps) != row.laps or abs(actual - row.actual_sec) > 0.001:
            raise ValueError(f"Replay input mismatch: {row.event_name}")
        pit_cost = len(plan.pit_laps) * config.simulation.pit_loss_seconds
        old_pace = (row.baseline_sec - pit_cost) / row.laps
        parts = timing_components(laps, plan.pit_laps)
        new_pace = old_pace
        if pd.notna(row.quali_best_lap_sec):
            new_pace = row.quali_best_lap_sec + offsets.get(row.event_name, pooled_offset)
        correction = (new_pace - old_pace) * row.laps
        start_mean_only = row.simulated_sec + start_allowance + mean_uplift * row.laps
        after = start_mean_only + correction
        diagnoses.append({
            "event_name": row.event_name, "actual_sec": actual,
            "before_sec": row.simulated_sec, "after_sec": after,
            "before_error_sec": row.simulated_sec - actual,
            "start_mean_only_error_sec": start_mean_only - actual,
            "after_error_sec": after - actual,
            "old_pace_sec": old_pace, "new_pace_sec": new_pace,
            "pace_gap_total_sec": (parts["clean_median_sec"] - old_pace) * row.laps,
            "simulated_tyre_adjustment_sec": row.simulated_sec - row.baseline_sec,
            "fixed_pit_cost_sec": pit_cost, **parts,
        })
    frame = pd.DataFrame(diagnoses)
    frame.to_csv(args.replay / "timing_diagnostics.csv", index=False, float_format="%.4f")
    history.to_csv(args.replay / "timing_diagnostics_training.csv", index=False)
    summary = {
        "fit_years": [2022, 2023], "evaluation_year": 2024, "training_races": len(history),
        "start_allowance_sec": start_allowance, "mean_uplift_per_lap_sec": mean_uplift,
        "pooled_qualifying_offset_sec": pooled_offset,
        "metrics": {
            variant: {"mae_sec": frame[column].abs().mean(), "bias_sec": frame[column].mean()}
            for variant, column in (("before", "before_error_sec"),
                                    ("start_mean_only", "start_mean_only_error_sec"),
                                    ("after", "after_error_sec"))
        },
    }
    (args.replay / "timing_diagnostics_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(frame.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
