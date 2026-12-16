"""Read-only release checks. Successful execution is not predictive validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def audit_run(directory: str | Path) -> dict:
    root = Path(directory)
    problems = []

    def read(name):
        try:
            value = json.loads((root / name).read_text())
            if not isinstance(value, dict):
                raise ValueError("Expected an object")
            return value
        except (OSError, ValueError) as exc:
            problems.append(f"{name}: {exc}")
            return {}

    status = read("retraining_status.json")
    manifest = read("verified_manifest.json")
    validation = read("validation_report.json")
    metrics = read("model_metrics.json")
    if status.get("state") != "complete":
        problems.append("Real-data run has not completed")
    if manifest.get("used_synthetic_data") is not False:
        problems.append("Real-data provenance is not confirmed")
    hashes = manifest.get("sha256", {})
    required = {
        "pace_model.joblib", "training_features.csv", "inference_features.csv",
        "validation_predictions.csv", "validation_report.json", "model_metrics.json",
    }
    if not required.issubset(hashes):
        problems.append("Manifest does not cover all required model/evaluation artifacts")
    for name, expected in hashes.items():
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()):
            problems.append(f"Unsafe manifest path: {name}")
        elif not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            problems.append(f"Missing or modified artifact: {name}")
    if validation.get("protocol") != "latest_season_holdout":
        problems.append("Temporal holdout evaluation is missing")
    return {
        "artifact_integrity_passed": not problems,
        "issues": problems,
        "recorded_state": status.get("state", "unknown"),
        "updated_utc": status.get("updated_utc"),
        "selected_algorithm": validation.get("selected_algorithm"),
        "holdout_year": validation.get("holdout_year"),
        "metrics": metrics,
        "baseline_improvement_supported": (
            not problems and validation.get("baseline_improvement_supported") is True
        ),
        "strategy_effectiveness_validated": False,
        "scope": "Artifact integrity is not proof of optimal strategy or causal race benefit.",
    }
