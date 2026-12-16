"""Inspect saved evidence without training, downloading, or modifying outputs."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1_strategy_lab.models.evidence import audit_run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-dir", default="reports/verified_redbull_2025")
    args = parser.parse_args()
    report = audit_run(args.reports_dir)
    print(json.dumps(report, indent=2))
    return 0 if report["artifact_integrity_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
