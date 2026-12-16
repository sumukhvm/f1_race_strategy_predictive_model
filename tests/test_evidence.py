import hashlib
import json

from f1_strategy_lab.models.evidence import audit_run


def test_absent_run_is_not_verified(tmp_path):
    result = audit_run(tmp_path)
    assert not result["artifact_integrity_passed"]
    assert not result["baseline_improvement_supported"]


def test_checksum_verification_and_tamper_detection(tmp_path):
    contents = {
        "retraining_status.json": {"state": "complete"},
        "validation_report.json": {"protocol": "latest_season_holdout"},
        "model_metrics.json": {"mae": 1.0},
    }
    for name, data in contents.items():
        (tmp_path / name).write_text(json.dumps(data))
    for name in ("pace_model.joblib", "training_features.csv", "inference_features.csv",
                 "validation_predictions.csv"):
        (tmp_path / name).write_text("test fixture, not a real model")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir()}
    (tmp_path / "verified_manifest.json").write_text(json.dumps({
        "used_synthetic_data": False, "sha256": hashes,
    }))
    assert audit_run(tmp_path)["artifact_integrity_passed"]
    (tmp_path / "model_metrics.json").write_text('{"mae":0}')
    assert not audit_run(tmp_path)["artifact_integrity_passed"]
    assert not audit_run(tmp_path)["strategy_effectiveness_validated"]
