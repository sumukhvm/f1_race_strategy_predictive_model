from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


META_COLS = {"year", "event_name", "team", "driver", "prediction_cutoff", "weather_source", "data_source", "practice_session"}


@dataclass(slots=True)
class FeatureSet:
    frame: pd.DataFrame
    feature_cols: list[str]
    target_col: str


def prepare_feature_set(df: pd.DataFrame, target_col: str = "target_race_pace") -> FeatureSet:
    if df.empty:
        return FeatureSet(frame=df.copy(), feature_cols=[], target_col=target_col)

    work = df.copy()

    # Keep missing values until the training-only preprocessing pipeline.
    feature_cols = [
        c for c in work.columns
        if c not in META_COLS and c != target_col and not c.startswith("target_")
    ]
    return FeatureSet(frame=work, feature_cols=feature_cols, target_col=target_col)


def align_inference_features(
    train_features: list[str],
    inference_df: pd.DataFrame,
) -> pd.DataFrame:
    out = inference_df.copy()
    for col in train_features:
        if col not in out.columns:
            out[col] = float("nan")
    drop_cols = [c for c in out.columns if c not in train_features]
    if drop_cols:
        out = out.drop(columns=drop_cols)
    return out[train_features]
