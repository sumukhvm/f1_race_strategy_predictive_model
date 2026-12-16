"""Evaluate frozen timing corrections on previously unused 2025 race outcomes."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from urllib.parse import quote

import requests
import numpy as np
import pandas as pd

from replay_strategy import (
    audit_run,
    evaluate_strategies,
    fit,
    load_config,
    recorded_plan,
)


from f1_strategy_lab.pipeline import _event_laps
from f1_strategy_lab.strategy.simulator import expected_clean_lap_times
from replay_timing_diagnostics import timing_components

ARCHIVE = "https://huggingface.co/buckets/tracinginsights/2025/resolve"


def load_archive_laps(event, driver, cache, offline, *, year=2025, session="Race"):
    name = event if year == 2025 and session == "Race" else f"{year} {event} {session}"
    path = cache / f"{name}.json"
    if path.exists():
        data = json.loads(path.read_text())
    elif offline:
        raise FileNotFoundError(path)
    else:
        archive = ARCHIVE.replace("/2025/", f"/{year}/")
        response = requests.get(
            f"{archive}/{quote(event, safe='')}/{quote(session, safe='')}/{driver}/laptimes.json",
            timeout=15,
        )
        response.raise_for_status()
        data = response.json()
        path.write_text(json.dumps(data))
    fields = {
        "drv": "Driver", "lap": "LapNumber", "stint": "Stint", "compound": "Compound",
        "status": "TrackStatus", "pin": "PitInTime", "pout": "PitOutTime", "time": "LapTime",
    }
    laps = pd.DataFrame({field: data[key] for key, field in fields.items()})
    laps = laps.mask(laps.eq("None"))
    laps["LapTime"] = pd.to_timedelta(pd.to_numeric(laps.LapTime), unit="s")
    if session != "Race":
        laps["IsAccurate"] = data["iacc"]
        laps["Deleted"] = data["del"]
    return laps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use cached timing only")
    parser.add_argument("--out-dir", type=Path, default=Path("reports/timing_correction_validation"))
    parser.add_argument("--fresh-green-laps", action="store_true",
                        help="Compare clean laps from previously unscored dry races")
    parser.add_argument("--practice-pace-fix", action="store_true",
                        help="Test a historical practice-to-race offset on the matched lap sample")
    args = parser.parse_args()
    if args.practice_pace_fix and not args.fresh_green_laps:
        parser.error("--practice-pace-fix requires --fresh-green-laps")
    source = Path("reports/verified_redbull_2025")
    if not audit_run(source)["artifact_integrity_passed"]:
        raise ValueError("Source run failed integrity audit")
    report = Path("reports/strategy_replay_2024")
    timing = json.loads((report / "timing_diagnostics_summary.json").read_text())
    features = pd.read_csv(source / "training_features.csv")
    past = features[features.year.isin(timing["fit_years"])].copy()
    reference = past.quali_best_lap_sec.fillna(past.fp2_avg_lap_sec)
    pooled_original = (past.target_race_pace - reference.fillna(past.quali_best_lap_sec.median())).median()
    past["offset"] = past.target_race_pace - past.quali_best_lap_sec
    comparable = past[past.offset.gt(0)]
    pooled = comparable.offset.median()
    by_event = comparable.groupby("event_name").offset.agg(["sum", "count"])
    offsets = (by_event["sum"] + 2 * pooled) / (by_event["count"] + 2)
    repeats = by_event["count"].to_dict()
    practice_gaps = past.assign(
        gap=past.target_race_pace - past.fp2_best_lap_sec
    ).dropna(subset=["gap"])
    practice_pooled = practice_gaps.gap.median()
    practice_circuits = practice_gaps.groupby("event_name").gap.agg(["sum", "count"])
    practice_offsets = (practice_circuits["sum"] + practice_pooled) / (practice_circuits["count"] + 1)
    practice_support = practice_circuits["count"].to_dict()
    if not np.isclose(pooled, timing["pooled_qualifying_offset_sec"]):
        raise ValueError("Frozen historical pace fit differs from previous replay")
    wear_rows = pd.read_csv("reports/strategy_calibration/timing_observations.csv")
    fallback = fit(wear_rows[wear_rows.year.isin(timing["fit_years"])])["wear_by_compound"]

    previous = pd.read_csv(report / "timing_diagnostics.csv")
    previous["support"] = previous.event_name.map(repeats).fillna(0).astype(int)
    previous["guarded_error_sec"] = previous.after_error_sec.where(
        previous.support.ge(2), previous.start_mean_only_error_sec
    )

    cfg = load_config("configs/redbull_2025.yaml")
    results = []
    events = pd.read_csv(source / "features_2025.csv")
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    previous.to_csv(out_dir / "replay_2024_guarded.csv", index=False)
    if args.fresh_green_laps:
        previous_replays = pd.read_csv(out_dir / "replay_2025.csv")
        previously_scored = set(previous_replays.loc[previous_replays.status.eq("scored"), "event_name"])
        events = events[~events.event_name.isin(previously_scored)]
    observations_csv = out_dir / ("fresh_green_laps_2025.csv" if args.fresh_green_laps else "replay_2025.csv")
    if args.practice_pace_fix:
        observations_csv = out_dir / "fresh_green_laps_2025_pace_diagnostics.csv"
    cache = out_dir / "archive"
    cache.mkdir(exist_ok=True)
    for row in events.itertuples():
        event = row.event_name
        print(event, flush=True)
        record = {"event_name": event, "status": "scored", "support": repeats.get(event, 0)}
        try:
            raw_laps = load_archive_laps(event, row.driver, cache, args.offline)
            plan, laps = recorded_plan(raw_laps, row.driver, require_green=not args.fresh_green_laps)
            if len(laps) != _event_laps(event, 0):
                raise ValueError("Recorded distance differs from scheduled distance")
        except ValueError as exc:
            record.update(status="excluded", reason=str(exc))
        except (OSError, KeyError, requests.RequestException) as exc:
            record.update(status="unavailable", reason=f"{type(exc).__name__}: {exc}")
        else:
            distance = len(laps)
            actual = laps.LapTime.dt.total_seconds().sum()
            ref = row.quali_best_lap_sec if pd.notna(row.quali_best_lap_sec) else row.fp2_avg_lap_sec
            if pd.isna(ref):
                ref = past.quali_best_lap_sec.median()
            pace = ref + pooled_original
            wear = {}
            for compound, default in fallback.items():
                suffix = "deg_" + compound.lower()
                practice = getattr(row, "fp2_" + suffix)
                quali = getattr(row, "quali_" + suffix)
                wear[compound] = practice if pd.notna(practice) else quali if pd.notna(quali) else default
            if args.fresh_green_laps:
                if record["support"] >= 2 and pd.notna(row.quali_best_lap_sec):
                    pace = row.quali_best_lap_sec + offsets[event]
                pace += timing["mean_uplift_per_lap_sec"]
                mask = (
                    laps.TrackStatus.astype(str).eq("1") & laps.LapNumber.gt(1)
                    & laps.PitInTime.isna() & laps.PitOutTime.isna()
                ).to_numpy()
                if mask.sum() < 20:
                    record.update(status="excluded", reason="Fewer than 20 eligible laps")
                else:
                    observed = laps.LapTime.dt.total_seconds().to_numpy()[mask]
                    before_laps = expected_clean_lap_times(plan, distance, pace, wear, wear["MEDIUM"])[mask]
                    after_laps = expected_clean_lap_times(plan, distance, pace, wear, fallback["MEDIUM"])[mask]
                    record.update(
                        laps=int(mask.sum()), actual_sec=float(observed.sum()),
                        before_sec=float(before_laps.sum()), after_sec=float(after_laps.sum()),
                        before_error_sec=float((before_laps - observed).sum()),
                        anchored_error_sec=float((after_laps - observed).sum()),
                        medium_wear_sec_per_lap=wear["MEDIUM"],
                    )
                    if args.practice_pace_fix:
                        has_qualifying = pd.notna(row.quali_best_lap_sec)
                        use_practice = pd.notna(row.fp2_best_lap_sec) and (
                            not has_qualifying
                            or (record["support"] < 2 and practice_support.get(event, 0) >= 2)
                        )
                        fixed_pace = pace
                        if use_practice:
                            fixed_pace = (
                                row.fp2_best_lap_sec + practice_offsets.get(event, practice_pooled)
                                + timing["mean_uplift_per_lap_sec"]
                            )
                        fixed_laps = expected_clean_lap_times(
                            plan, distance, fixed_pace, wear, fallback["MEDIUM"]
                        )[mask]
                        missing_only = fixed_laps if not has_qualifying else after_laps
                        capped = fixed_laps if not has_qualifying or fixed_pace < pace else after_laps
                        record.update(
                            used_practice_fix=use_practice, original_pace_sec=pace,
                            revised_pace_sec=fixed_pace, revised_sec=float(fixed_laps.sum()),
                            revised_error_sec=float((fixed_laps - observed).sum()),
                            missing_qualifying_fix_error_sec=float((missing_only - observed).sum()),
                            practice_cap_error_sec=float((capped - observed).sum()),
                        )
                results.append(record)
                continue
            before = evaluate_strategies(
                [plan], distance, pace, wear, 0.0, 0.0, 0.0,
                replace(cfg.simulation, safety_car_probability=0.0),
                random_state=cfg.model.random_state,
            ).iloc[0].expected_race_time
            start_mean = before + timing["start_allowance_sec"] + distance * timing["mean_uplift_per_lap_sec"]
            circuit = start_mean
            if pd.notna(row.quali_best_lap_sec):
                circuit += distance * (row.quali_best_lap_sec + offsets.get(event, pooled) - pace)
            guarded = circuit if record["support"] >= 2 else start_mean
            anchored = evaluate_strategies(
                [plan], distance, pace, wear, 0.0, 0.0, 0.0,
                replace(cfg.simulation, safety_car_probability=0.0),
                random_state=cfg.model.random_state,
                reference_medium_degradation=fallback["MEDIUM"],
            ).iloc[0].expected_race_time
            components = timing_components(laps, plan.pit_laps)
            guarded_pace = pace
            if record["support"] >= 2 and pd.notna(row.quali_best_lap_sec):
                guarded_pace = row.quali_best_lap_sec + offsets[event]
            pit_cost = len(plan.pit_laps) * cfg.simulation.pit_loss_seconds
            record.update(laps=distance, actual_sec=actual, before_error_sec=before - actual,
                          start_mean_only_error_sec=start_mean - actual,
                          after_error_sec=circuit - actual, guarded_error_sec=guarded - actual,
                          anchored_error_sec=guarded + (anchored - before) - actual,
                          anchor_adjustment_sec=anchored - before,
                          medium_wear_sec_per_lap=wear["MEDIUM"],
                          clean_pace_error_total_sec=(guarded_pace - components["clean_median_sec"]) * distance,
                          tyre_adjustment_sec=before - pace * distance - pit_cost,
                          model_pit_cost_sec=pit_cost, **components)
        results.append(record)
        pd.DataFrame(results).to_csv(observations_csv, index=False)
    frame = pd.DataFrame(results)
    frame.to_csv(observations_csv, index=False)
    scored = frame[frame.status.eq("scored")]
    counts = frame.status.value_counts().to_dict()
    counts["pending"] = len(events) - len(frame)
    metrics = {}
    variants = (
        (("weekend_wear_reference", "before_error_sec"), ("fixed_wear_reference", "anchored_error_sec"))
        if args.fresh_green_laps else
        (("uncorrected", "before_error_sec"),
         ("start_mean", "start_mean_only_error_sec"),
         ("original_correction", "after_error_sec"),
         ("guarded_correction", "guarded_error_sec"),
         ("guarded_fixed_wear_reference", "anchored_error_sec"))
    )
    periods = ((2025, scored),) if args.fresh_green_laps else ((2024, previous), (2025, scored))
    if args.practice_pace_fix:
        variants += (
            ("practice_when_qualifying_missing", "missing_qualifying_fix_error_sec"),
            ("practice_also_when_qualifying_history_sparse", "revised_error_sec"),
            ("practice_cap_when_qualifying_history_sparse", "practice_cap_error_sec"),
        )
    for year, data in periods:
        metrics[year] = {
            variant: {"mae_sec": float(errors.abs().mean()), "bias_sec": float(errors.mean()),
                      "races": len(errors)}
            for variant, column in variants
            if (errors := data.get(column, pd.Series(dtype=float))).size
        }
    summary = {"source_2025": ARCHIVE, "2025_coverage": counts, "metrics": metrics,
               "historical_medium_reference": fallback["MEDIUM"]}
    summary_name = "fresh_green_laps_summary.json" if args.fresh_green_laps else "summary.json"
    if args.practice_pace_fix:
        summary_name = "fresh_green_laps_pace_diagnostics_summary.json"
    (out_dir / summary_name).write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
