"""Estimate dry strategy inputs from cached timing and evaluate on a later season."""

import argparse
import json
import sys
from pathlib import Path

import fastf1
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1_strategy_lab.data.fastf1_pipeline import (
    _filter_team_driver,
    _load_session,
    setup_fastf1_cache,
)
from f1_strategy_lab.models.evidence import audit_run

DEFAULT_WEAR = {"SOFT": 0.16, "MEDIUM": 0.11, "HARD": 0.08}
DEFAULT_PIT = 21.5


def stint_observations(clean):
    for _, stint in clean.groupby(["Driver", "Stint"]):
        stint = stint.dropna(subset=["TyreLife"])
        if len(stint) < 8 or stint.Compound.nunique() != 1:
            continue
        age = stint.TyreLife.to_numpy()
        seconds = stint.LapTime.dt.total_seconds().to_numpy()
        dx = age[:, None] - age[None, :]
        usable = dx >= 3
        if usable.sum() < 8:
            continue
        slope = np.median((seconds[:, None] - seconds[None, :])[usable] / dx[usable])
        yield {"kind": "wear", "compound": stint.Compound.iloc[0], "observed": float(slope)}


def pit_observations(raw, clean):
    # Compare the pit-in/out lap pair with nearby clean laps before and after.
    clean_laps = clean.set_index("LapNumber").LapTime.dt.total_seconds()
    if not clean_laps.index.is_unique or raw.LapNumber.duplicated().any():
        return
    raw = raw.set_index("LapNumber")
    for lap in raw.index[raw.PitInTime.notna() & raw.PitOutTime.isna()]:
        pair = raw.reindex([lap, lap + 1])
        if not pair.TrackStatus.astype(str).eq("1").all() or pd.isna(pair.PitOutTime.iloc[1]):
            continue
        compounds = pair.Compound
        if not compounds.isin(DEFAULT_WEAR).all():
            continue
        before = clean_laps.reindex([lap - 3, lap - 2, lap - 1]).dropna()
        after = clean_laps.reindex([lap + 2, lap + 3, lap + 4]).dropna()
        if min(len(before), len(after)) < 2:
            continue
        seconds = pair.LapTime.dt.total_seconds()
        if seconds.isna().any():
            continue
        yield {"kind": "pit", "compound": "", "observed": float(
            seconds.sum() - before.median() - after.median()
        )}


def fit(rows):
    pit = rows[rows.kind == "pit"]
    wear = rows[rows.kind == "wear"]
    if pit.empty or set(wear.compound) != set(DEFAULT_WEAR):
        raise ValueError("Insufficient pit or stint coverage")
    # Each weekend contributes equally to a track estimate or compound median.
    event_pit = pit.groupby(["event_name", "year"])["observed"].median()
    track_pit = event_pit.groupby(level=0).median().clip(lower=5)
    return {
        "pit_by_event": track_pit.to_dict(),
        "pit_default": float(max(5, event_pit.median())),
        "wear_by_compound": wear.groupby(["compound", "event_name", "year"])["observed"].median()
        .groupby(level=0).median().clip(lower=0).to_dict(),
    }


def evaluate(rows, model):
    results = {}
    for kind, group in rows.groupby("kind"):
        if kind == "pit":
            fitted = group.event_name.map(model["pit_by_event"]).fillna(model["pit_default"])
            default = DEFAULT_PIT
        else:
            fitted = group.compound.map(model["wear_by_compound"])
            default = group.compound.map(DEFAULT_WEAR)
        group = group.assign(calibrated_error=(group["observed"] - fitted).abs(),
                             default_error=(group["observed"] - default).abs())
        means = group.groupby("event_name")[["calibrated_error", "default_error"]].mean().mean()
        results[kind] = {"observations": len(group), "weekends": group.event_name.nunique(),
                         "calibrated_mae": float(means.calibrated_error),
                         "default_mae": float(means.default_error)}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("reports/verified_redbull_2025"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/strategy_calibration"))
    args = parser.parse_args()
    if not audit_run(args.source)["artifact_integrity_passed"]:
        raise ValueError("The historical source run failed its integrity audit")
    manifest = json.loads((args.source / "verified_manifest.json").read_text())
    setup_fastf1_cache(manifest["config"]["paths"]["fastf1_cache"])
    fastf1.Cache.offline_mode(True)
    fastf1.set_log_level("ERROR")
    observations = []
    skipped = []
    for year in (2022, 2023, 2024):
        events = pd.read_csv(args.source / f"features_{year}.csv").event_name
        for event in events:
            print(f"{year} {event}", flush=True)
            try:
                laps = _load_session(year, event, "R").laps
            except (RuntimeError, ValueError, fastf1.exceptions.DataNotLoadedError) as exc:
                skipped.append({"year": year, "event_name": event, "reason": str(exc)})
                continue
            raw = laps.loc[laps.Driver.eq(manifest["config"]["target_driver"])]
            clean = _filter_team_driver(raw, manifest["config"]["team"], manifest["config"]["target_driver"])
            clean = clean[clean.LapNumber.gt(1)]
            for observation in [*stint_observations(clean), *pit_observations(raw, clean)]:
                observations.append({"year": year, "event_name": event, **observation})
    rows = pd.DataFrame(observations)
    historical = rows[rows.year < 2024]
    holdout = rows[rows.year == 2024]
    scores = evaluate(holdout, fit(historical))
    if set(scores) != {"pit", "wear"}:
        raise ValueError("Insufficient held-out pit or stint observations")
    report = {"fit_years": [2022, 2023], "holdout_year": 2024, "evaluation": scores,
              "skipped": skipped, "model": fit(rows)}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.out_dir / "timing_observations.csv", index=False)
    (args.out_dir / "calibration.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
