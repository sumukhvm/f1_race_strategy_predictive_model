from __future__ import annotations

import numpy as np

from f1_strategy_lab.config.settings import ModelConfig
from f1_strategy_lab.data.synthetic import synthetic_training_data
from f1_strategy_lab.features.feature_builder import prepare_feature_set
from f1_strategy_lab.models.pace_model import PaceModel


def test_pace_model_train_and_predict() -> None:
    df = synthetic_training_data(n_events=90, random_state=123)
    fset = prepare_feature_set(df, target_col="target_race_pace")

    model = PaceModel(
        ModelConfig(
            test_size=0.2, random_state=123, n_estimators=80, learning_rate=0.06, max_depth=3
        )
    )
    metrics = model.train(fset.frame, feature_cols=fset.feature_cols, target_col=fset.target_col)

    assert {"mae", "rmse", "r2"}.issubset(metrics.keys())
    assert np.isfinite(metrics["rmse"])

    preds = model.predict(fset.frame[fset.feature_cols])
    assert len(preds) == len(fset.frame)


def test_feature_preparation_excludes_outcomes_and_preserves_missing_values() -> None:
    import pandas as pd

    frame = pd.DataFrame(
        {
            "year": [2023, 2024],
            "pace": [90.0, np.nan],
            "target_race_pace": [91.0, 92.0],
            "target_points": [25, 18],
            "target_finish_position": [1, 2],
        }
    )
    result = prepare_feature_set(frame)
    assert result.feature_cols == ["pace"]
    assert pd.isna(result.frame.loc[1, "pace"])


def test_latest_season_is_held_out_and_model_can_be_reloaded(tmp_path) -> None:
    import pandas as pd

    frame = pd.DataFrame(
        {
            "year": [2022] * 10 + [2023] * 10 + [2024] * 5,
            "pace": np.arange(25, dtype=float) + 80,
            "target_race_pace": np.arange(25, dtype=float) + 82,
        }
    )
    fset = prepare_feature_set(frame)
    model = PaceModel(ModelConfig(n_estimators=10))
    metrics = model.train(fset.frame, fset.feature_cols)
    assert metrics["validation_rows"] == 5
    assert metrics["training_rows"] == 20
    assert metrics["baseline_mae"] > 0
    path = tmp_path / "model.joblib"
    model.save(path)
    np.testing.assert_allclose(
        model.predict(frame[["pace"]]), PaceModel.load(path).predict(frame[["pace"]])
    )


def test_direct_training_rejects_outcome_features() -> None:
    import pandas as pd
    import pytest

    frame = pd.DataFrame({"target_points": [1, 2, 3], "target_race_pace": [90, 91, 92]})
    with pytest.raises(ValueError, match="outcome"):
        PaceModel(ModelConfig()).train(frame, ["target_points"])


def test_algorithm_selection_never_uses_final_holdout_targets():
    import pandas as pd

    frame = pd.DataFrame(
        {
            "year": [2022] * 12 + [2023] * 12 + [2024] * 12,
            "quali_best_lap_sec": np.arange(36, dtype=float) + 80,
            "target_race_pace": np.arange(36, dtype=float) + 90,
        }
    )
    features = prepare_feature_set(frame)
    first = PaceModel(ModelConfig(n_estimators=10))
    first.train(features.frame, features.feature_cols)
    frame.loc[frame.year == 2024, "target_race_pace"] += 100
    second = PaceModel(ModelConfig(n_estimators=10))
    second.train(frame, features.feature_cols)
    assert first.validation_report["selection_mae"] == second.validation_report["selection_mae"]
    assert first.artifacts.algorithm == second.artifacts.algorithm
    np.testing.assert_allclose(
        first.validation_predictions.predicted_pace_sec,
        second.validation_predictions.predicted_pace_sec,
    )


def test_reference_uses_same_event_practice_before_global_fill():
    import pandas as pd

    frame = pd.DataFrame({"quali_best_lap_sec": [80, np.nan, np.nan],
                          "fp2_avg_lap_sec": [85, 110, np.nan]})
    np.testing.assert_allclose(PaceModel._reference(frame, "quali_best_lap_sec", 95),
                               [80, 110, 95])


def test_duplicate_weekends_rejected():
    import pandas as pd
    import pytest

    frame = pd.DataFrame({"year": [2022] * 4, "event_name": ["A"] * 4,
                          "pace": [80] * 4, "target_race_pace": [85] * 4})
    with pytest.raises(ValueError, match="Duplicate"):
        PaceModel(ModelConfig()).train(frame, ["pace"])
