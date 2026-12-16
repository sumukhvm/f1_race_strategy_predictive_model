"""Score the frozen missing-qualifying fallback on unused 2026 race pace."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from validate_timing_correction import audit_run, load_archive_laps
from f1_strategy_lab.data.fastf1_pipeline import _filter_team_driver


def clean_seconds(laps):
    clean = _filter_team_driver(laps, "", "VER")
    return clean.loc[clean.LapNumber.gt(1), "LapTime"].dt.total_seconds()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    source = Path("reports/verified_redbull_2025")
    if not audit_run(source)["artifact_integrity_passed"]:
        raise ValueError("Source run failed integrity audit")
    past = pd.read_csv(source / "training_features.csv").query("year in [2022, 2023]")
    quali = past.quali_best_lap_sec
    legacy_offset = (past.target_race_pace - quali.fillna(past.fp2_avg_lap_sec).fillna(quali.median())).median()
    gaps = past.assign(gap=past.target_race_pace - past.fp2_best_lap_sec).dropna(subset=["gap"])
    pooled = gaps.gap.median()
    track = gaps.groupby("event_name").gap.agg(["sum", "count"])
    offsets = ((track["sum"] + pooled) / (track["count"] + 1)).to_dict()
    # Fixed cohort of circuits shared by the 2025 and 2026 calendars.
    events = [
        "Australian", "Chinese", "Japanese", "Miami", "Canadian", "Monaco",
        "Austrian", "British", "Belgian", "Hungarian", "Dutch", "Italian",
        "Azerbaijan", "Singapore", "United States", "Mexico City", "São Paulo",
        "Las Vegas", "Qatar", "Abu Dhabi",
    ]
    out = Path("reports/practice_fallback_2026")
    cache = out / "archive"
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in events:
        event = name + " Grand Prix"
        row = {"event_name": event}
        try:
            sessions = {
                session: clean_seconds(load_archive_laps(
                    event, "VER", cache, args.offline, year=2026, session=session
                ))
                for session in ("Race", "Qualifying")
            }
            practice = pd.Series(dtype=float)
            practice_session = None
            for session in ("Practice 2", "Practice 3", "Practice 1"):
                try:
                    practice = clean_seconds(load_archive_laps(
                        event, "VER", cache, args.offline, year=2026, session=session
                    ))
                except (FileNotFoundError, requests.HTTPError) as exc:
                    if isinstance(exc, requests.HTTPError) and exc.response.status_code != 404:
                        raise
                    continue
                if not practice.empty:
                    practice_session = session
                    break
            if practice.empty or len(sessions["Race"]) < 20:
                row.update(status="excluded", reason="Insufficient clean race or practice laps")
            else:
                actual = sessions["Race"].median()
                before = practice.median() + legacy_offset
                after = practice.min() + offsets.get(event, pooled)
                row.update(
                    status="scored", qualifying_available=not sessions["Qualifying"].empty,
                    practice_session=practice_session, clean_race_laps=len(sessions["Race"]),
                    actual_sec=actual, before_sec=before, after_sec=after,
                    before_error_sec=before - actual, after_error_sec=after - actual,
                )
        except (OSError, ValueError, KeyError, requests.RequestException) as exc:
            row.update(status="unavailable", reason=str(exc))
        print(event, row["status"], flush=True)
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "pace_by_race.csv", index=False)
    scored = frame[frame.status.eq("scored")]
    summary = {"coverage": frame.status.value_counts().to_dict(), "groups": {}}
    for label, group in scored.groupby("qualifying_available"):
        errors = group[["before_error_sec", "after_error_sec"]].abs()
        summary["groups"]["masked" if label else "natural"] = {
            "races": len(group), "before_mae_sec_per_lap": errors.before_error_sec.mean(),
            "after_mae_sec_per_lap": errors.after_error_sec.mean(),
            "improved_races": int(np.sum(errors.after_error_sec < errors.before_error_sec)),
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
