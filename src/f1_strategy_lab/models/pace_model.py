from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from f1_strategy_lab.config.settings import ModelConfig


@dataclass(slots=True)
class PaceModelArtifacts:
    feature_cols: list[str]
    target_col: str
    metrics: dict[str, float]
    algorithm: str = "gradient_boosting"
    reference_col: str | None = None
    reference_fill: float = 0.0


class PaceModel:
    """Predict dry green-flag race pace relative to pre-race circuit pace.

    With three seasons, choose the algorithm on season two, evaluate once on
    season three, then refit on all seasons. Never select on the final holdout.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        self.cfg = cfg
        self.pipeline: Pipeline | None = None
        self.artifacts: PaceModelArtifacts | None = None
        self.validation_predictions = pd.DataFrame()
        self.validation_report: dict[str, Any] = {}

    def _build_pipeline(
        self, frame: pd.DataFrame, feature_cols: list[str], algorithm: str = "gradient_boosting"
    ) -> Pipeline:
        numeric = [c for c in feature_cols if pd.api.types.is_numeric_dtype(frame[c])]
        categorical = [c for c in feature_cols if c not in numeric]
        prep = ColumnTransformer(
            [
                (
                    "num",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    numeric,
                ),
                (
                    "cat",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                        ]
                    ),
                    categorical,
                ),
            ]
        )
        if algorithm == "ridge":
            estimator = Ridge(alpha=10.0)
        elif algorithm == "median_offset":
            estimator = DummyRegressor(strategy="median")
        else:
            estimator = GradientBoostingRegressor(
                n_estimators=self.cfg.n_estimators,
                learning_rate=self.cfg.learning_rate,
                max_depth=self.cfg.max_depth,
                min_samples_leaf=3,
                random_state=self.cfg.random_state,
                loss="huber",
            )
        return Pipeline([("prep", prep), ("model", estimator)])

    @staticmethod
    def _reference(frame: pd.DataFrame, column: str | None, fill: float) -> np.ndarray:
        if column is None:
            return np.zeros(len(frame))
        values = pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if column == "quali_best_lap_sec" and "fp2_avg_lap_sec" in frame:
            practice = pd.to_numeric(frame["fp2_avg_lap_sec"], errors="coerce")
            values = values.fillna(practice.replace([np.inf, -np.inf], np.nan))
        return values.fillna(fill).to_numpy(float)

    def _fit(self, frame, cols, target, algorithm, reference):
        fill = float(frame[reference].median()) if reference else 0.0
        if not np.isfinite(fill):
            fill = 0.0
        model = self._build_pipeline(frame, cols, algorithm)
        model.fit(
            frame[cols], frame[target].to_numpy(float) - self._reference(frame, reference, fill)
        )
        return model, fill

    def train(
        self, frame: pd.DataFrame, feature_cols: list[str], target_col: str = "target_race_pace"
    ) -> dict[str, float]:
        if frame.empty:
            raise ValueError("Training frame is empty")
        if not feature_cols or len(feature_cols) != len(set(feature_cols)):
            raise ValueError("Provide a nonempty, unique feature schema")
        if {"year", "event_name"}.issubset(frame) and frame.duplicated(
            ["year", "event_name"]
        ).any():
            raise ValueError("Duplicate race weekends would invalidate evaluation")
        if any(c.startswith("target_") for c in feature_cols):
            raise ValueError("Race outcome columns cannot be used as pre-race features")
        if not np.isfinite(frame[target_col].to_numpy(float)).all():
            raise ValueError("Training targets must be finite; do not impute race outcomes")
        reference = next(
            (c for c in ("quali_best_lap_sec", "fp2_avg_lap_sec") if c in feature_cols), None
        )
        years = sorted(int(y) for y in frame["year"].unique()) if "year" in frame else []
        if len(years) > 1:
            train = frame[frame.year < years[-1]]
            validation = frame[frame.year == years[-1]]
            protocol = "latest_season_holdout"
        else:
            train, validation = train_test_split(
                frame, test_size=self.cfg.test_size, random_state=self.cfg.random_state
            )
            protocol = "random_holdout_single_season_not_temporal"
        if len(train) < 2 or len(validation) < 2:
            raise ValueError("At least two training and validation rows are required")

        selected = "gradient_boosting"
        selection_scores = {}
        if len(years) >= 3:
            development = train[train.year < years[-2]]
            tuning = train[train.year == years[-2]]
            if len(development) >= 5 and len(tuning) >= 2:
                for algorithm in ("median_offset", "ridge", "gradient_boosting"):
                    candidate, fill = self._fit(
                        development, feature_cols, target_col, algorithm, reference
                    )
                    predictions = candidate.predict(tuning[feature_cols]) + self._reference(
                        tuning, reference, fill
                    )
                    selection_scores[algorithm] = float(
                        mean_absolute_error(tuning[target_col], predictions)
                    )
                selected = min(selection_scores, key=selection_scores.get)

        model, fill = self._fit(train, feature_cols, target_col, selected, reference)
        preds = model.predict(validation[feature_cols]) + self._reference(
            validation, reference, fill
        )
        offset = float(
            np.median(train[target_col].to_numpy(float) - self._reference(train, reference, fill))
        )
        baseline = self._reference(validation, reference, fill) + offset
        y = validation[target_col].to_numpy(float)
        metrics = {
            "mae": float(mean_absolute_error(y, preds)),
            "rmse": float(np.sqrt(mean_squared_error(y, preds))),
            "r2": float(r2_score(y, preds)),
            "baseline_mae": float(mean_absolute_error(y, baseline)),
            "global_median_mae": float(
                mean_absolute_error(y, np.full(len(y), train[target_col].median()))
            ),
            "validation_rows": float(len(validation)),
            "training_rows": float(len(train)),
        }
        rng = np.random.default_rng(self.cfg.random_state)
        error = np.abs(y - preds)
        bootstrap = np.mean(error[rng.integers(0, len(error), size=(2000, len(error)))], axis=1)
        metrics["mae_ci_low"] = float(np.percentile(bootstrap, 2.5))
        metrics["mae_ci_high"] = float(np.percentile(bootstrap, 97.5))
        improvement = np.abs(y - baseline) - error
        paired = np.mean(
            improvement[rng.integers(0, len(error), size=(2000, len(error)))], axis=1
        )
        metrics["baseline_improvement_sec"] = float(improvement.mean())
        metrics["improvement_ci_low"] = float(np.percentile(paired, 2.5))
        metrics["improvement_ci_high"] = float(np.percentile(paired, 97.5))
        self.validation_predictions = validation[
            [c for c in ("year", "event_name", "team", "driver") if c in validation]
        ].copy()
        self.validation_predictions["actual_pace_sec"] = y
        self.validation_predictions["predicted_pace_sec"] = preds
        self.validation_predictions["baseline_pace_sec"] = baseline
        self.validation_predictions["absolute_error_sec"] = error
        self.validation_report = {
            "protocol": protocol,
            "training_years": years[:-1],
            "holdout_year": years[-1] if years else None,
            "selection_year": years[-2] if selection_scores else None,
            "selection_mae": selection_scores,
            "selected_algorithm": selected,
            "target": "median clean dry green-flag race lap seconds",
            "reference": reference,
            "baseline": "pre-race reference + training median race offset",
            "beats_baseline": metrics["mae"] < metrics["baseline_mae"],
            "baseline_improvement_supported": metrics["improvement_ci_low"] > 0,
            "missing_fraction_training": train[feature_cols].isna().mean().to_dict(),
            "missing_fraction_holdout": validation[feature_cols].isna().mean().to_dict(),
            "all_missing_training_features": [c for c in feature_cols if train[c].isna().all()],
            "bootstrap_assumption": "Race weekends treated as independent; small-sample interval is exploratory",
            "uncertainty": "95% bootstrap interval for holdout MAE; not a per-race prediction interval",
        }
        self.pipeline, full_fill = self._fit(frame, feature_cols, target_col, selected, reference)
        self.artifacts = PaceModelArtifacts(
            feature_cols, target_col, metrics, selected, reference, full_fill
        )
        return metrics

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None or self.artifacts is None:
            raise RuntimeError("Model is not trained/loaded")
        reference = getattr(self.artifacts, "reference_col", None)
        missing = set(self.artifacts.feature_cols) - set(frame)
        if missing:
            raise ValueError(f"Missing inference columns: {sorted(missing)}")
        inputs = frame[self.artifacts.feature_cols]
        return self.pipeline.predict(inputs) + self._reference(
            inputs, reference, getattr(self.artifacts, "reference_fill", 0.0)
        )

    def save(self, path: str | Path) -> None:
        if self.pipeline is None or self.artifacts is None:
            raise RuntimeError("No trained model to save")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": self.pipeline,
                "artifacts": self.artifacts,
                "validation_report": self.validation_report,
            },
            target,
        )

    @classmethod
    def load(cls, path: str | Path) -> "PaceModel":
        payload = joblib.load(path)
        model = cls(ModelConfig())
        model.pipeline, model.artifacts = payload["pipeline"], payload["artifacts"]
        model.validation_report = payload.get("validation_report", {})
        return model
