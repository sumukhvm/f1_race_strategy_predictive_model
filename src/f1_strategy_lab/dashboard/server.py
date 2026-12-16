from __future__ import annotations

import csv
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from f1_strategy_lab.utils.io import load_json


NUMERIC_FIELDS = {
    "predicted_base_lap_sec",
    "stops",
    "first_pit_lap",
    "fallback_2_stops",
    "fallback_2_first_pit_lap",
    "fallback_3_stops",
    "fallback_3_first_pit_lap",
    "expected_race_time",
    "pit_loss_sec",
    "next_plan_gap_sec",
    "win_probability",
    "strategy_score",
    "robustness_window",
    "year",
}


def _to_float(value: str) -> float | None:
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _read_strategy_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            parsed: dict[str, Any] = {}
            for key, value in row.items():
                if key in NUMERIC_FIELDS:
                    parsed[key] = _to_float(value) if value not in (None, "") else None
                else:
                    parsed[key] = value
            rows.append(parsed)
    return rows


def _resolve_path(path_hint: str | None, run_dir: Path, fallback_filename: str) -> Path:
    candidates: list[Path] = [run_dir / fallback_filename]

    if path_hint:
        hinted = Path(path_hint)
        candidate = hinted if hinted.is_absolute() else run_dir / hinted
        if candidate.resolve().is_relative_to(run_dir.resolve()):
            candidates.append(candidate)

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    raise FileNotFoundError(
        f"Could not locate '{fallback_filename}'. Checked hints: {[str(c) for c in candidates]}"
    )


def find_latest_locked_snapshot(lock_root: str | Path) -> Path | None:
    root = Path(lock_root)
    if not root.exists() or not root.is_dir():
        return None

    snapshots = [
        d
        for d in root.iterdir()
        if d.is_dir() and (d / "manifest.json").exists()
    ]
    if not snapshots:
        return None

    return max(snapshots, key=lambda p: p.stat().st_mtime)


def _build_kpis(summary: dict[str, Any], championship: dict[str, Any]) -> dict[str, Any]:
    metrics = summary.get("metrics", {}) if isinstance(summary, dict) else {}
    return {
        "training_rows": summary.get("training_rows") if isinstance(summary, dict) else None,
        "inference_rows": summary.get("inference_rows") if isinstance(summary, dict) else None,
        "mae": metrics.get("mae"),
        "rmse": metrics.get("rmse"),
        "r2": metrics.get("r2"),
        "driver_title_probability": championship.get("driver_title_probability"),
        "constructors_title_probability": championship.get("constructors_title_probability"),
    }


def _top_rounds(rows: list[dict[str, Any]], limit: int = 5) -> list[dict[str, Any]]:
    ordered = sorted(
        rows,
        key=lambda r: (
            float(r.get("win_probability") or 0.0),
            -float(r.get("expected_race_time") or 0.0),
        ),
        reverse=True,
    )
    return ordered[:limit]


def build_dashboard_payload(
    snapshot_dir: str | Path | None = None,
    lock_root: str | Path = "reports/locks",
    reports_dir: str | Path = "reports",
) -> dict[str, Any]:
    run_dir: Path
    if snapshot_dir:
        run_dir = Path(snapshot_dir).resolve()
    else:
        latest = find_latest_locked_snapshot(lock_root)
        run_dir = latest.resolve() if latest else Path(reports_dir).resolve()

    if not run_dir.exists():
        raise FileNotFoundError(
            f"Run directory not found: {run_dir}. Run pipeline first or pass --snapshot-dir explicitly."
        )

    evidence = None
    if (run_dir / "retraining_status.json").exists() or (run_dir / "verified_manifest.json").exists():
        from f1_strategy_lab.models.evidence import audit_run

        evidence = audit_run(run_dir)
        if not evidence["artifact_integrity_passed"]:
            raise ValueError("Verified run is incomplete or modified: " + "; ".join(evidence["issues"]))

    manifest_path = run_dir / "manifest.json"
    run_summary_path = run_dir / "run_summary.json"

    if manifest_path.exists():
        manifest = load_json(manifest_path) or {}
        summary = manifest.get("summary", {})
        round_validation = manifest.get("round_validation", {})
        outputs_map = manifest.get("outputs", {})
        created_at = manifest.get("created_at_utc")
        mode = "locked"
    else:
        manifest = {}
        summary = load_json(run_summary_path) or {}
        round_validation = {
            "all_rounds_present": None,
            "expected_rounds": None,
            "produced_rounds": summary.get("inference_rows") if isinstance(summary, dict) else None,
            "missing_events": [],
            "extra_events": [],
        }
        outputs_map = summary.get("outputs", {}) if isinstance(summary, dict) else {}
        created_at = None
        mode = "reports"

    strategy_path = _resolve_path(
        outputs_map.get("strategy_recommendations") if isinstance(outputs_map, dict) else None,
        run_dir,
        "strategy_recommendations_2025.csv",
    )
    championship_path = _resolve_path(
        outputs_map.get("championship_projection") if isinstance(outputs_map, dict) else None,
        run_dir,
        "championship_projection_2025.json",
    )

    rows = _read_strategy_rows(strategy_path)
    championship = load_json(championship_path) or {}
    # Backward compatibility: strip deprecated championship point projections.
    if isinstance(championship, dict):
        championship.pop("projected_driver_points", None)
        championship.pop("projected_teammate_points", None)
        championship.pop("projected_constructors_points", None)

    payload = {
        "evidence": evidence,
        "source": {
            "mode": mode,
            "path": str(run_dir),
            "created_at_utc": created_at,
            "manifest_present": manifest_path.exists(),
        },
        "summary": summary,
        "round_validation": round_validation,
        "kpis": _build_kpis(summary, championship),
        "championship": championship,
        "strategy_rows": rows,
        "top_rounds": _top_rounds(rows),
        "manifest": manifest,
    }
    return payload


def _dashboard_html() -> str:
    template = Path(__file__).with_name("index.html").read_text(encoding="utf-8")
    geometry = Path(__file__).with_name("circuit_maps.json").read_text(encoding="utf-8")
    return template.replace("__CIRCUIT_GEOMETRY__", geometry.replace("</", "<\\/"))


class _Handler(BaseHTTPRequestHandler):
    payload_text = "{}"
    html_text = _dashboard_html()

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path in {"/", "/index.html", "/overview", "/races", "/strategy"}:
            body = self.html_text.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/data":
            body = self.payload_text.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/health":
            body = b"ok"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        self.send_response(404)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"not found")

    def log_message(self, format: str, *args: Any) -> None:
        return


def serve_dashboard(payload: dict[str, Any], host: str = "127.0.0.1", port: int = 8765) -> None:
    handler = _Handler
    handler.payload_text = json.dumps(payload)
    handler.html_text = _dashboard_html()

    server = ThreadingHTTPServer((host, port), handler)
    print(f"Dashboard available at http://{host}:{port}")
    print("Press Ctrl+C to stop")
    try:
        server.serve_forever()
    finally:
        server.server_close()
