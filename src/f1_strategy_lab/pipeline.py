from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from f1_strategy_lab.config.settings import ProjectConfig
from f1_strategy_lab.cv.track_state import load_cv_features_from_directory
from f1_strategy_lab.data.fastf1_pipeline import build_prerace_dataset, build_training_dataset
from f1_strategy_lab.data.synthetic import synthetic_training_data
from f1_strategy_lab.features.feature_builder import align_inference_features, prepare_feature_set
from f1_strategy_lab.models.contingency_ranker import ContingencyRanker
from f1_strategy_lab.models.pace_model import PaceModel
from f1_strategy_lab.strategy.championship import project_championship
from f1_strategy_lab.strategy.contingency import (
    contingency_reason_from_row,
    evaluate_strategies_with_contingencies,
)
from f1_strategy_lab.strategy.simulator import generate_candidate_strategies
from f1_strategy_lab.utils.io import ensure_dir, save_json


EVENT_LAP_HINTS = {
    "bahrain": 57,
    "saudi": 50,
    "australian": 58,
    "japanese": 53,
    "chinese": 56,
    "miami": 57,
    "imola": 63,
    "emilia romagna": 63,
    "monaco": 78,
    "canadian": 70,
    "spanish": 66,
    "austrian": 71,
    "british": 52,
    "hungarian": 70,
    "belgian": 44,
    "dutch": 72,
    "italian": 53,
    "azerbaijan": 51,
    "singapore": 62,
    "united states": 56,
    "mexico": 71,
    "sao paulo": 71,
    "las vegas": 50,
    "qatar": 57,
    "abu dhabi": 58,
}


def _event_laps(event_name: str, fallback: int) -> int:
    key = event_name.lower()
    for k, laps in EVENT_LAP_HINTS.items():
        if k in key:
            return laps
    return fallback


def _pick(row: pd.Series, options: list[str], fallback: float) -> float:
    for col in options:
        if col in row and pd.notna(row[col]):
            return float(row[col])
    return fallback


def _parse_compounds(compounds: str) -> list[str]:
    return [c.strip() for c in str(compounds).split("->") if c.strip()]


def _parse_pit_laps(pit_laps: str) -> list[int]:
    out: list[int] = []
    for x in str(pit_laps).split(","):
        x = x.strip()
        if not x:
            continue
        try:
            out.append(int(x))
        except ValueError:
            continue
    return out


def _plan_text(compounds: str, pit_laps: str) -> str:
    c = _parse_compounds(compounds)
    pits = _parse_pit_laps(pit_laps)
    if not c:
        return "No strategy data"
    if not pits:
        return f"Start on {c[0]} and run full race (0 planned stops)"

    steps: list[str] = [f"Start on {c[0]}"]
    for i, pit in enumerate(pits):
        next_compound = c[min(i + 1, len(c) - 1)]
        steps.append(f"Pit on lap {pit} -> {next_compound}")
    return "; ".join(steps)


def _fallback_payload(row: pd.Series, prefix: str) -> dict[str, Any]:
    compounds = str(row.get("compounds", ""))
    pits = str(row.get("pit_laps", ""))
    start_compound = _parse_compounds(compounds)[0] if _parse_compounds(compounds) else ""
    first_pit = _parse_pit_laps(pits)[0] if _parse_pit_laps(pits) else None
    return {
        f"{prefix}_strategy": str(row.get("strategy", "")),
        f"{prefix}_stops": int(row.get("stops", 0)),
        f"{prefix}_start_compound": start_compound,
        f"{prefix}_pit_laps": pits,
        f"{prefix}_first_pit_lap": first_pit,
        f"{prefix}_plan": _plan_text(compounds, pits),
        f"{prefix}_trigger": contingency_reason_from_row(row),
    }


def _load_cv_features(videos_dir: str | None, cfg: ProjectConfig) -> dict[str, dict[str, float]]:
    if not videos_dir:
        return {}
    return load_cv_features_from_directory(
        videos_dir=videos_dir,
        frame_stride=cfg.cv.frame_stride,
        min_contour_area=cfg.cv.min_contour_area,
    )


def run_season_pipeline(
    cfg: ProjectConfig,
    videos_dir: str | None = None,
    synthetic_fallback: bool = True,
    training_data: pd.DataFrame | None = None,
    inference_data: pd.DataFrame | None = None,
) -> dict[str, Any]:
    if any(year >= cfg.target_year for year in cfg.training_years):
        raise ValueError("Training years must precede the prediction season")
    reports_dir = ensure_dir(cfg.paths.reports_dir)
    cv_features = _load_cv_features(videos_dir, cfg)

    # Training set
    train_df: pd.DataFrame
    used_synthetic_training = False
    synthetic_years = cfg.training_years or [cfg.target_year - 3, cfg.target_year - 2, cfg.target_year - 1]
    try:
        train_df = training_data.copy() if training_data is not None else build_training_dataset(
            years=cfg.training_years,
            team=cfg.team,
            driver=cfg.target_driver,
            fastf1_cache_dir=cfg.paths.fastf1_cache,
            weather_cache_dir=cfg.paths.weather_cache,
            cv_features_by_event=cv_features,
        )
    except Exception as exc:
        if not synthetic_fallback:
            raise
        print(f"[WARN] Falling back to synthetic training data: {exc}")
        train_df = synthetic_training_data(
            random_state=cfg.model.random_state,
            team=cfg.team,
            driver=cfg.target_driver,
            years=synthetic_years,
        )
        used_synthetic_training = True

    if train_df.empty:
        if not synthetic_fallback:
            raise RuntimeError("Training dataset is empty")
        train_df = synthetic_training_data(
            random_state=cfg.model.random_state,
            team=cfg.team,
            driver=cfg.target_driver,
            years=synthetic_years,
        )
        used_synthetic_training = True

    feature_set = prepare_feature_set(train_df, target_col="target_race_pace")
    model = PaceModel(cfg.model)
    metrics = model.train(
        frame=feature_set.frame,
        feature_cols=feature_set.feature_cols,
        target_col=feature_set.target_col,
    )
    model.save(reports_dir / "pace_model.joblib")
    model.validation_predictions.to_csv(reports_dir / "validation_predictions.csv", index=False)
    save_json(reports_dir / "validation_report.json", model.validation_report)

    train_df.to_csv(reports_dir / "training_features.csv", index=False)
    save_json(reports_dir / "model_metrics.json", metrics)

    # Inference set for 2025 race weekends
    inference_df: pd.DataFrame
    used_synthetic_inference = False
    try:
        inference_df = inference_data.copy() if inference_data is not None else build_prerace_dataset(
            year=cfg.target_year,
            team=cfg.team,
            driver=cfg.target_driver,
            fastf1_cache_dir=cfg.paths.fastf1_cache,
            weather_cache_dir=cfg.paths.weather_cache,
            cv_features_by_event=cv_features,
        )
    except Exception as exc:
        if not synthetic_fallback:
            raise
        print(f"[WARN] Falling back to synthetic pre-race set: {exc}")
        inference_df = train_df.copy()
        used_synthetic_inference = True

    if inference_df.empty:
        if not synthetic_fallback:
            raise RuntimeError("Inference dataset is empty")
        inference_df = train_df.copy()
        used_synthetic_inference = True

    drop_targets = [c for c in ["target_race_pace", "target_finish_position", "target_points"] if c in inference_df]
    if drop_targets:
        inference_df = inference_df.drop(columns=drop_targets)

    # If synthetic fallback is used, generate a clean 24-race shell for 2025.
    if used_synthetic_inference:
        n = min(24, len(inference_df))
        inference_df = inference_df.head(n).copy()
        inference_df["year"] = cfg.target_year
        inference_df["event_name"] = [f"Round_{i+1:02d}" for i in range(len(inference_df))]

    inference_df.to_csv(reports_dir / "inference_features.csv", index=False)
    x_inf = align_inference_features(feature_set.feature_cols, inference_df)
    base_pace_preds = model.predict(x_inf)

    rec_df = plan_season(cfg, inference_df, base_pace_preds)

    championship = project_championship(rec_df, target_driver=cfg.target_driver, team=cfg.team)
    championship["used_synthetic_training"] = used_synthetic_training
    championship["used_synthetic_inference"] = used_synthetic_inference
    save_json(reports_dir / f"championship_projection_{cfg.target_year}.json", championship)

    summary = {
        "training_rows": int(len(train_df)),
        "inference_rows": int(len(inference_df)),
        "metrics": {k: round(v, 6) for k, v in metrics.items()},
        "validation": model.validation_report,
        "data_provenance": {"synthetic_training": used_synthetic_training, "synthetic_inference": used_synthetic_inference},
        "outputs": {
            "training_features": str(reports_dir / "training_features.csv"),
            "inference_features": str(reports_dir / "inference_features.csv"),
            "validation_report": str(reports_dir / "validation_report.json"),
            "validation_predictions": str(reports_dir / "validation_predictions.csv"),
            "model_metrics": str(reports_dir / "model_metrics.json"),
            "model": str(reports_dir / "pace_model.joblib"),
            "strategy_recommendations": str(reports_dir / f"strategy_recommendations_{cfg.target_year}.csv"),
            "championship_projection": str(reports_dir / f"championship_projection_{cfg.target_year}.json"),
        },
    }
    save_json(reports_dir / "run_summary.json", summary)
    return summary


def plan_season(
    cfg: ProjectConfig, inference_df: pd.DataFrame, base_pace_preds: np.ndarray,
    calibration: dict | None = None,
) -> pd.DataFrame:
    """Simulate saved pre-race inputs without refitting or reselecting the pace model."""
    if len(inference_df) != len(base_pace_preds):
        raise ValueError("One pace prediction per race is required")
    reports_dir = ensure_dir(cfg.paths.reports_dir)
    calibration = calibration or {}
    wear_defaults = calibration.get("wear_by_compound", {})
    track_pit = calibration.get("pit_by_event", {})
    recommendations: list[dict[str, Any]] = []
    for idx, (_, row) in enumerate(inference_df.iterrows()):
        base_lap_time = float(base_pace_preds[idx])
        total_laps = _event_laps(str(row.get("event_name", "")), cfg.strategy.default_total_laps)

        wear = {}
        missing_wear = []
        for compound, default in {"SOFT": 0.16, "MEDIUM": 0.11, "HARD": 0.08}.items():
            suffix = f"deg_{compound.lower()}"
            observed = _pick(row, [f"fp2_{suffix}", f"quali_{suffix}", suffix], float("nan"))
            if pd.isna(observed):
                missing_wear.append(compound)
                observed = wear_defaults.get(compound, default)
            wear[compound] = observed

        fuel_proxy = _pick(row, ["fp2_fuel_load_proxy", "quali_fuel_load_proxy", "fuel_load_proxy"], 0.95)
        traffic_idx = _pick(row, ["cv_traffic_index"], 0.5)
        cv_rain = _pick(row, ["cv_rain_index"], 0.05)
        weather_rain = _pick(row, ["weather_precip_mm"], 0.0)
        rain_idx = min(2.0, cv_rain + weather_rain / 5.0)

        event = str(row.get("event_name", ""))
        event_name = event.lower()
        pit_loss = track_pit.get(event, calibration.get("pit_default", cfg.simulation.pit_loss_seconds))
        qatar_limit = cfg.target_year == 2025 and "qatar" in event_name
        candidates = generate_candidate_strategies(
            total_laps=total_laps, compounds=cfg.strategy.compounds,
            minimum_stops=2 if cfg.target_year == 2025 and ("monaco" in event_name or qatar_limit) else 1,
            max_stint_laps=25 if qatar_limit else None,
        )
        contingency_table = evaluate_strategies_with_contingencies(
            candidates=candidates,
            total_laps=total_laps,
            base_lap_time=base_lap_time,
            degradation=wear,
            fuel_load_proxy=fuel_proxy,
            traffic_index=traffic_idx,
            rain_index=rain_idx,
            cfg=replace(cfg.simulation, pit_loss_seconds=pit_loss),
            random_state=cfg.model.random_state + idx,
        )

        contingency_table.to_csv(reports_dir / f"strategy_candidates_{idx + 1:02d}.csv", index=False)
        baseline_ranked = contingency_table.sort_values(
            by=["baseline_strategy_score", "baseline_expected_race_time"],
            ascending=[False, True],
        ).reset_index(drop=True)
        best = baseline_ranked.iloc[0]

        ranker = ContingencyRanker(random_state=cfg.model.random_state + idx)
        ranked = ranker.rank(contingency_table).ranked
        fallback_rows = ranked[ranked["strategy"].astype(str) != str(best["strategy"])].head(2)
        if len(fallback_rows) < 2:
            extra = baseline_ranked[
                ~baseline_ranked["strategy"].astype(str).isin(
                    [str(best["strategy"])] + fallback_rows["strategy"].astype(str).tolist()
                )
            ].head(2 - len(fallback_rows))
            fallback_rows = pd.concat([fallback_rows, extra], ignore_index=True)

        rec: dict[str, Any] = {
            "assumed_degradation_compounds": ",".join(c for c in missing_wear if c not in wear_defaults),
            "historical_degradation_compounds": ",".join(c for c in missing_wear if c in wear_defaults),
            "next_plan_gap_sec": round(float(
                (baseline_ranked.iloc[1:]["baseline_expected_race_time"]
                 - best["baseline_expected_race_time"]).abs().min()
            ), 3) if len(baseline_ranked) > 1 else None,
            "max_stint_laps": 25 if qatar_limit else None,
            "tyre_inventory_status": "assumed_fresh_sets_not_verified",
            "race_rule_note": "25 laps per fresh tyre set; prior set usage must also be checked" if qatar_limit else (
                "Minimum two stops for Monaco 2025" if cfg.target_year == 2025 and "monaco" in event_name else "Two dry compounds assumed"
            ),
            "total_laps": total_laps,
            "strategy_scope": "dry_race_sensitivity_analysis",
            "pit_loss_source": (
                "historical_circuit" if event in track_pit
                else "historical_pooled" if "pit_default" in calibration
                else "configured_assumption"
            ),
            "pit_loss_sec": round(pit_loss, 2),
            "year": int(row.get("year", cfg.target_year)),
            "event_name": str(row.get("event_name", f"Round_{idx+1:02d}")),
            "team": cfg.team,
            "driver": cfg.target_driver,
            "predicted_base_lap_sec": round(base_lap_time, 3),
            "best_strategy": str(best["strategy"]),
            "compounds": str(best["compounds"]),
            "pit_laps": str(best["pit_laps"]),
            "stops": int(best["stops"]),
            "start_compound": _parse_compounds(str(best["compounds"]))[0] if _parse_compounds(str(best["compounds"])) else "",
            "first_pit_lap": (_parse_pit_laps(str(best["pit_laps"]))[0] if _parse_pit_laps(str(best["pit_laps"])) else None),
            "strategy_plan": _plan_text(str(best["compounds"]), str(best["pit_laps"])),
            "expected_race_time": round(float(best["baseline_expected_race_time"]), 3),
            "win_probability": round(float(best["baseline_win_probability"]), 4),
            "strategy_score": round(float(best["baseline_strategy_score"]), 3),
            "robustness_window": round(float(best["baseline_robustness_window"]), 3),
        }

        if len(fallback_rows) >= 1:
            rec.update(_fallback_payload(fallback_rows.iloc[0], "fallback_2"))
        else:
            rec.update(
                {
                    "fallback_2_strategy": "",
                    "fallback_2_stops": 0,
                    "fallback_2_start_compound": "",
                    "fallback_2_pit_laps": "",
                    "fallback_2_first_pit_lap": None,
                    "fallback_2_plan": "",
                    "fallback_2_trigger": "",
                }
            )
        if len(fallback_rows) >= 2:
            rec.update(_fallback_payload(fallback_rows.iloc[1], "fallback_3"))
        else:
            rec.update(
                {
                    "fallback_3_strategy": "",
                    "fallback_3_stops": 0,
                    "fallback_3_start_compound": "",
                    "fallback_3_pit_laps": "",
                    "fallback_3_first_pit_lap": None,
                    "fallback_3_plan": "",
                    "fallback_3_trigger": "",
                }
            )

        recommendations.append(rec)

    rec_df = pd.DataFrame(recommendations)
    rec_df.to_csv(reports_dir / f"strategy_recommendations_{cfg.target_year}.csv", index=False)
    return rec_df
