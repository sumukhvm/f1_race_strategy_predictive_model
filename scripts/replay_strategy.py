"""Replay recorded dry green-flag plans using cached race timing."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import fastf1
import numpy as np
import pandas as pd

from calibrate_strategy import (
    DEFAULT_WEAR,
    _load_session,
    audit_run,
    fit,
    setup_fastf1_cache,
)
from f1_strategy_lab.config.settings import load_config
from f1_strategy_lab.strategy.simulator import StrategyCandidate, evaluate_strategies


def recorded_plan(laps, driver, *, require_green=True):
    laps = laps.loc[laps.Driver.eq(driver)].sort_values("LapNumber")
    if len(laps) < 6 or laps.LapNumber.tolist() != list(range(1, len(laps) + 1)):
        raise ValueError("Missing or duplicate lap records")
    if laps.LapTime.isna().any():
        raise ValueError("Missing lap times")
    if not laps.Compound.isin(DEFAULT_WEAR).all():
        raise ValueError("Wet or unknown compound")
    # Ignore the start lap for flag screening only. It still counts toward total time.
    if require_green and not laps.TrackStatus.iloc[1:].astype(str).eq("1").all():
        raise ValueError("Non-green track status")
    if laps.Stint.isna().any():
        raise ValueError("Missing stint labels")
    change = laps.Stint.ne(laps.Stint.shift()).iloc[1:].to_numpy()
    compounds = [laps.Compound.iloc[0], *laps.Compound.iloc[1:][change]]
    pits = laps.LapNumber.iloc[:-1][change].astype(int).tolist()
    if pits != laps.loc[laps.PitInTime.notna(), "LapNumber"].tolist():
        raise ValueError("Stint transitions do not match pit entries")
    if [lap + 1 for lap in pits] != laps.loc[
        laps.PitOutTime.notna() & laps.LapNumber.gt(1), "LapNumber"
    ].tolist():
        raise ValueError("Missing or unmatched pit exit")
    if not np.array_equal(laps.Compound.to_numpy()[1:][~change],
                          laps.Compound.to_numpy()[:-1][~change]):
        raise ValueError("Compound changes within a stint")
    return StrategyCandidate("recorded_plan", compounds, pits), laps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("reports/verified_redbull_2025"))
    parser.add_argument("--observations", type=Path,
                        default=Path("reports/strategy_calibration/timing_observations.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/strategy_replay_2024"))
    args = parser.parse_args()
    if not audit_run(args.source)["artifact_integrity_passed"]:
        raise ValueError("Source run failed integrity audit")
    cfg = load_config("configs/redbull_2025.yaml")
    setup_fastf1_cache(cfg.paths.fastf1_cache)
    fastf1.Cache.offline_mode(True)
    fastf1.set_log_level("ERROR")

    observations = pd.read_csv(args.observations)
    historical = fit(observations[observations.year.isin([2022, 2023])])
    holdout = pd.read_csv(args.source / "validation_predictions.csv")
    features = pd.read_csv(args.source / "features_2024.csv")
    joined = holdout.merge(features, on=["year", "event_name", "team", "driver"], validate="one_to_one")
    if len(joined) != len(holdout) or not joined.year.eq(2024).all():
        raise ValueError("Expected complete 2024 holdout feature join")
    race_rows, excluded = [], []
    for row in joined.itertuples(index=False):
        try:
            session = _load_session(row.year, row.event_name, "R")
            result = session.results.loc[session.results.Abbreviation.eq(row.driver)].iloc[0]
            if result.Status != "Finished":
                raise ValueError(f"Driver status: {result.Status}")
            candidate, laps = recorded_plan(session.laps, row.driver)
        except (ValueError, IndexError, RuntimeError, fastf1.exceptions.DataNotLoadedError) as exc:
            excluded.append({"event_name": row.event_name, "reason": str(exc)})
            continue
        actual = laps.LapTime.dt.total_seconds().sum()
        distance = len(laps)
        baseline = row.predicted_pace_sec * distance + len(candidate.pit_laps) * cfg.simulation.pit_loss_seconds
        for label, defaults in (
            ("original", DEFAULT_WEAR),
            ("historical_fallback", historical["wear_by_compound"]),
        ):
            wear = {}
            for compound, default in defaults.items():
                suffix = "deg_" + compound.lower()
                practice = getattr(row, "fp2_" + suffix)
                quali = getattr(row, "quali_" + suffix)
                wear[compound] = practice if pd.notna(practice) else quali if pd.notna(quali) else default
            predicted = evaluate_strategies(
                [candidate], distance, row.predicted_pace_sec, wear,
                0.0, 0.0, 0.0, replace(cfg.simulation, safety_car_probability=0.0),
                random_state=cfg.model.random_state,
            ).iloc[0]
            race_rows.append({
                "event_name": row.event_name, "variant": label, "laps": distance,
                "compounds": "->".join(candidate.compounds),
                "pit_laps": ",".join(map(str, candidate.pit_laps)),
                "actual_sec": actual, "simulated_sec": predicted.expected_race_time,
                "baseline_sec": baseline, "error_sec": predicted.expected_race_time - actual,
                "baseline_error_sec": baseline - actual,
            })
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(excluded).to_csv(args.out_dir / "excluded.csv", index=False)
    if not race_rows:
        raise ValueError("No eligible races. See excluded.csv")
    races = pd.DataFrame(race_rows)
    races.to_csv(args.out_dir / "race_timings.csv", index=False, float_format="%.3f")
    summary = {
        "holdout_year": 2024,
        "eligible_races": int(races.event_name.nunique()),
        "excluded_races": len(excluded),
        "metrics": {
            name: {
                "mae_sec": float(group.error_sec.abs().mean()),
                "mean_signed_error_sec": float(group.error_sec.mean()),
                "flat_pace_baseline_mae_sec": float(group.baseline_error_sec.abs().mean()),
            }
            for name, group in races.groupby("variant")
        },
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
