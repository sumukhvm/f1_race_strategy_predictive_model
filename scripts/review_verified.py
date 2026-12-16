"""Review fixed holdout evidence and regenerate constrained dry plans without retraining."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from f1_strategy_lab.config.settings import load_config
from f1_strategy_lab.features.feature_builder import align_inference_features
from f1_strategy_lab.models.evidence import audit_run
from f1_strategy_lab.models.pace_model import PaceModel
from f1_strategy_lab.pipeline import plan_season
from f1_strategy_lab.utils.io import save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="reports/verified_redbull_2025")
    parser.add_argument("--out-dir", default="reports/reviewed_redbull_2025")
    parser.add_argument("--config", default="configs/redbull_2025.yaml")
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    source, out = Path(args.source).resolve(), Path(args.out_dir).resolve()
    evidence = audit_run(source)
    if not evidence["artifact_integrity_passed"]:
        raise ValueError("Source run failed integrity audit")
    if out == source or (out.exists() and any(out.iterdir())):
        raise ValueError("Choose an empty output directory to preserve existing evidence")
    cfg = load_config(args.config)
    manifest = json.loads((source / "verified_manifest.json").read_text())
    original = manifest["config"]
    for key in ("team", "target_driver", "training_years", "target_year"):
        if getattr(cfg, key) != original[key]:
            raise ValueError(f"Configuration mismatch: {key}")
    cfg.paths.reports_dir = str(out)
    out.mkdir(parents=True, exist_ok=True)
    for name in manifest["sha256"]:
        shutil.copy2(source / name, out / name)
    save_json(out / "retraining_status.json", {"state": "reviewing_strategies"})
    # joblib is only loaded after auditing this trusted, locally produced run.
    model = PaceModel.load(out / "pace_model.joblib")
    inputs = pd.read_csv(out / "inference_features.csv")
    predictions = model.predict(align_inference_features(model.artifacts.feature_cols, inputs))
    calibration = {}
    if args.calibration:
        calibration_report = json.loads(args.calibration.read_text())
        if max(calibration_report["fit_years"] + [calibration_report["holdout_year"]]) >= cfg.target_year:
            raise ValueError("Calibration data must precede the target season")
        evaluation = calibration_report["evaluation"]
        model_inputs = calibration_report["model"]
        if evaluation["pit"]["calibrated_mae"] < evaluation["pit"]["default_mae"]:
            calibration.update(pit_by_event=model_inputs["pit_by_event"], pit_default=model_inputs["pit_default"])
        if evaluation["wear"]["calibrated_mae"] < evaluation["wear"]["default_mae"]:
            calibration["wear_by_compound"] = model_inputs["wear_by_compound"]
        save_json(out / "strategy_calibration.json", {**calibration_report, "applied": calibration})
    plans = plan_season(cfg, inputs, predictions, calibration=calibration)
    validation = pd.read_csv(out / "validation_predictions.csv")
    features = pd.read_csv(out / "features_2024.csv")
    residuals = validation.merge(features, on=["year", "event_name", "team", "driver"],
                                 validate="one_to_one")
    residuals["signed_error_sec"] = residuals.predicted_pace_sec - residuals.actual_pace_sec
    residuals["reference_source"] = residuals.quali_best_lap_sec.notna().map(
        {True: "qualifying", False: "practice_or_training_fallback"}
    )
    residuals.sort_values("absolute_error_sec", ascending=False).to_csv(
        out / "holdout_error_review.csv", index=False
    )
    worst = residuals.sort_values("absolute_error_sec", ascending=False).head(5)
    gaps = plans.next_plan_gap_sec
    review = {
        "holdout_tuned": False,
        "selected_algorithm": evidence["selected_algorithm"],
        "holdout_mae_sec": evidence["metrics"]["mae"],
        "worst_errors": worst[["event_name", "absolute_error_sec", "reference_source"]].to_dict("records"),
        "plans_requiring_assumed_degradation": int(plans.assumed_degradation_compounds.ne("").sum()),
        "near_tied_plans_under_one_second": int((gaps < 1).sum()),
        "pace_effect_on_strategy_ranking": "Uniform base pace shifts all candidate times equally; ranking is driven by tyre and pit assumptions",
        "strategy_effectiveness_validated": False,
        "historical_pit_loss_races": int(plans.pit_loss_source.str.startswith("historical").sum()),
        "historical_degradation_races": int(plans.historical_degradation_compounds.ne("").sum()),
        "qatar_rule_source": "https://press.pirelli.com/another-desert-this-time-in-doha/",
        "qatar_constraint": "Maximum 25 laps per fresh tyre set; prior set usage and inventory remain unverified",
    }
    save_json(out / "research_review.json", review)
    summary = json.loads((out / "run_summary.json").read_text())
    summary["outputs"] = {key: str(out / Path(value).name) for key, value in summary["outputs"].items()}
    save_json(out / "run_summary.json", summary)
    report = ["# Verified research review", "", "The pace model and holdout evaluation are unchanged.", "",
              f"2024 holdout MAE: {review['holdout_mae_sec']:.3f} seconds. Selected model: median offset.",
              "The baseline won algorithm selection; complex models did not establish added value.", "",
              "## Largest pace errors", ""]
    report += [f"- {r.event_name}: {r.absolute_error_sec:.3f}s; reference: {r.reference_source}."
               for r in worst.itertuples()]
    report += ["", "## Strategy interpretation", "",
               f"{review['plans_requiring_assumed_degradation']} of 24 plans use an assumed degradation rate for at least one compound.",
               f"{review['near_tied_plans_under_one_second']} plans have another candidate less than one second away in simulated expected time.",
               review["pace_effect_on_strategy_ranking"] + ".",
               "Qatar candidates now respect a 25-lap maximum on fresh tyre sets; Monaco requires two stops.",
               "Tyre-set availability and prior usage remain unknown. These constraints do not certify operational legality.",
               "Reliability and driver-error scenarios are simplified perturbations; terminal failures are not recoverable.",
               "Weather sensitivity assumes dry tyres throughout and cannot recommend wet crossover.", "",
               "The held-out errors are diagnostic. No algorithm was retuned on this holdout."]
    (out / "RESEARCH_REVIEW.md").write_text("\n".join(report) + "\n")
    manifest["config"]["paths"]["reports_dir"] = str(out)
    manifest["created_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["parent_manifest_sha256"] = hashlib.sha256((source / "verified_manifest.json").read_bytes()).hexdigest()
    manifest["review"] = review
    manifest["sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()
                          if p.is_file() and p.name != "retraining_status.json"}
    save_json(out / "verified_manifest.json", manifest)
    save_json(out / "retraining_status.json", {"state": "complete", "updated_utc": manifest["created_utc"],
                                              "stage": "strategy_review_model_unchanged"})
    result = audit_run(out)
    if not result["artifact_integrity_passed"]:
        raise RuntimeError(result["issues"])
    print(json.dumps(review, indent=2))


if __name__ == "__main__":
    main()
