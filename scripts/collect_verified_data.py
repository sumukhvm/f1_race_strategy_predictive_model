"""Resume real-data feature acquisition without fitting or replacing any model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1_strategy_lab.config.settings import load_config
from f1_strategy_lab.data.fastf1_pipeline import (
    build_training_dataset,
    build_prerace_dataset,
    get_event_schedule,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/redbull_2025.yaml")
    parser.add_argument("--out-dir", default="reports/verified_redbull_2025")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    common = dict(
        team=cfg.team,
        driver=cfg.target_driver,
        fastf1_cache_dir=cfg.paths.fastf1_cache,
        weather_cache_dir=cfg.paths.weather_cache,
    )
    coverage = {}
    for year in cfg.training_years + [cfg.target_year]:
        print(f"COLLECT {year}", flush=True)
        frame = (
            build_training_dataset(years=[year], **common)
            if year != cfg.target_year
            else build_prerace_dataset(year=year, **common)
        )
        expected = set(get_event_schedule(year, cfg.paths.fastf1_cache)["EventName"])
        actual = set(frame.get("event_name", []))
        coverage[str(year)] = {
            "expected": len(expected),
            "usable": len(frame),
            "excluded_events": sorted(expected - actual),
        }
        frame.to_csv(out / f"features_{year}.csv", index=False)
        (out / "coverage.json").write_text(json.dumps(coverage, indent=2))
        print(f"SAVED {year}: {len(frame)}/{len(expected)} usable events", flush=True)
    print("COLLECTION COMPLETE", flush=True)


if __name__ == "__main__":
    main()
