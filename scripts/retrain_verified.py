"""Quota-respecting, resumable real-data training. Never publishes the UI."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import version

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1_strategy_lab.config.settings import load_config
from f1_strategy_lab.data.fastf1_pipeline import (
    FEATURE_SCHEMA,
    FastF1RateLimitError,
    build_prerace_dataset,
    build_training_dataset,
    get_event_schedule,
)
from f1_strategy_lab.pipeline import run_season_pipeline


def validate_frame(frame, year, cfg, inference=False):
    if frame.empty or len(frame) < 12:
        raise ValueError(f"Insufficient usable race weekends in {year}: {len(frame)}")
    for col, expected in (
        ("year", year),
        ("team", cfg.team),
        ("driver", cfg.target_driver),
        ("data_source", "fastf1"),
    ):
        if col not in frame or not (frame[col] == expected).all():
            raise ValueError(f"Invalid {col} provenance for {year}")
    if frame.event_name.duplicated().any():
        raise ValueError(f"Duplicate weekends in {year}")
    if inference and any(c.startswith("target_") for c in frame):
        raise ValueError("Inference dataset contains race outcomes")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/redbull_2025.yaml")
    parser.add_argument("--out-dir", default="reports/verified_redbull_2025")
    parser.add_argument("--wait-for-quota", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg.paths.reports_dir = str(out)
    status_file = out / "retraining_status.json"
    cooldown = out / "quota_resume.json"

    def status(state, **detail):
        info = {"state": state, "updated_utc": datetime.now(timezone.utc).isoformat(), **detail}
        temporary = status_file.with_suffix(".tmp")
        temporary.write_text(json.dumps(info, indent=2))
        temporary.replace(status_file)
        print(json.dumps(info), flush=True)

    common = dict(
        team=cfg.team,
        driver=cfg.target_driver,
        fastf1_cache_dir=cfg.paths.fastf1_cache,
        weather_cache_dir=cfg.paths.weather_cache,
    )
    frames, coverage = {}, {}
    try:
        for year in cfg.training_years + [cfg.target_year]:
            while True:
                resume_at = (
                    json.loads(cooldown.read_text()).get("resume_at", 0) if cooldown.exists() else 0
                )
                if resume_at > time.time():
                    status(
                        "waiting_for_api_quota",
                        year=year,
                        resume_utc=datetime.fromtimestamp(resume_at, timezone.utc).isoformat(),
                    )
                    if not args.wait_for_quota:
                        raise RuntimeError("API quota cooldown active; rerun with --wait-for-quota")
                    while time.time() < resume_at:
                        time.sleep(min(30, resume_at - time.time()))
                try:
                    status("collecting", year=year)
                    frame = (
                        build_prerace_dataset(year=year, **common)
                        if year == cfg.target_year
                        else build_training_dataset(years=[year], **common)
                    )
                    expected = set(get_event_schedule(year, cfg.paths.fastf1_cache).EventName)
                    break
                except FastF1RateLimitError:
                    # Persist across process restarts; never reset the API clock by retrying.
                    cooldown.write_text(json.dumps({"resume_at": time.time() + 3605}))
                    if not args.wait_for_quota:
                        raise
            exclusions = frame.attrs.get("exclusions", [])
            frame.to_csv(out / f"features_{year}.csv", index=False)
            missing = expected - set(frame.get("event_name", []))
            permitted = {
                e["event"]
                for e in exclusions
                if "clean dry race laps" in e["reason"]
                or "No usable dry pre-race laps" in e["reason"]
            }
            coverage[str(year)] = {
                "expected": len(expected),
                "usable": len(frame),
                "excluded": exclusions,
                "missing": sorted(missing),
                "schema": FEATURE_SCHEMA,
            }
            (out / "coverage.json").write_text(json.dumps(coverage, indent=2))
            if missing - permitted:
                raise RuntimeError(
                    f"Unexplained missing events in {year}: {sorted(missing - permitted)}"
                )
            validate_frame(frame, year, cfg, inference=year == cfg.target_year)
            frames[year] = frame

        status("training_and_simulating")
        train = pd.concat([frames[y] for y in cfg.training_years], ignore_index=True)
        summary = run_season_pipeline(
            cfg,
            synthetic_fallback=False,
            training_data=train,
            inference_data=frames[cfg.target_year],
        )
        files = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in out.iterdir()
            if p.is_file() and (p.suffix in {".csv", ".joblib"} or p.name in {
                "validation_report.json", "model_metrics.json", "coverage.json",
                "run_summary.json", f"championship_projection_{cfg.target_year}.json",
            })
        }
        manifest = {
            "config": asdict(cfg),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "runtime": {
                "python": platform.python_version(),
                **{name: version(name) for name in ("fastf1", "scikit-learn", "pandas", "numpy")},
            },
            "schema": FEATURE_SCHEMA,
            "coverage": coverage,
            "sha256": files,
            "validation": summary["validation"],
            "used_synthetic_data": False,
            "scope": "dry green-flag pace and assumed-condition strategy sensitivity; not live weather or calibrated win probabilities",
        }
        (out / "verified_manifest.json").write_text(json.dumps(manifest, indent=2))
        status("complete", metrics=summary["metrics"], validation=summary["validation"])
    except Exception as exc:
        status("blocked", error=str(exc))
        raise


if __name__ == "__main__":
    main()
