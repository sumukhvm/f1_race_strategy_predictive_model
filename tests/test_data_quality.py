from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from f1_strategy_lab.data.fastf1_pipeline import (
    _estimate_tire_degradation,
    _filter_team_driver,
    build_training_dataset,
    FastF1RateLimitError,
)
from f1_strategy_lab.data.weather import session_weather_features
from f1_strategy_lab.features.feature_builder import align_inference_features


def test_clean_laps_exclude_pits_flags_wet_and_deleted():
    laps = pd.DataFrame(
        {
            "Team": ["Red Bull Racing"] * 6,
            "Driver": ["VER"] * 6,
            "LapTime": pd.to_timedelta([90] * 6, unit="s"),
            "IsAccurate": [True] * 6,
            "PitInTime": [pd.NaT, pd.Timedelta(seconds=5), pd.NaT, pd.NaT, pd.NaT, pd.NaT],
            "TrackStatus": ["1", "1", "4", "1", "1", "1"],
            "Compound": ["MEDIUM", "MEDIUM", "MEDIUM", "INTERMEDIATE", "MEDIUM", "MEDIUM"],
            "Deleted": [False, False, False, False, True, False],
            "LapNumber": [1, 2, 3, 4, 5, 6],
        }
    )
    assert _filter_team_driver(laps, "RED BULL RACING", "VER").LapNumber.tolist() == [1, 6]


def test_degradation_uses_correct_tyre_age_and_separates_stints():
    laps = pd.DataFrame(
        {
            "Compound": ["MEDIUM"] * 12,
            "Stint": [1] * 6 + [2] * 6,
            "TyreLife": list(range(1, 7)) * 2,
            "LapTime": pd.to_timedelta(
                [90 + 0.1 * x for x in range(6)] + [110 + 0.1 * x for x in range(6)], unit="s"
            ),
        }
    )
    assert _estimate_tire_degradation(laps)["deg_medium"] == pytest.approx(0.1)


def test_weather_missing_is_not_fabricated():
    result = session_weather_features(SimpleNamespace(weather_data=pd.DataFrame()))
    assert all(np.isnan(v) for v in result.values())
    observed = session_weather_features(
        SimpleNamespace(
            weather_data=pd.DataFrame({"TrackTemp": [30, 32], "Rainfall": [False, True]})
        )
    )
    assert observed["weather_track_temp_c"] == 31


def test_inference_missing_stays_missing():
    assert pd.isna(align_inference_features(["pace"], pd.DataFrame({"unused": [1]})).iloc[0].pace)


def test_partial_training_never_succeeds_on_quota(monkeypatch):
    import f1_strategy_lab.data.fastf1_pipeline as module

    monkeypatch.setattr(module, "setup_fastf1_cache", lambda _: None)
    monkeypatch.setattr(module, "_testing_baseline_features", lambda **_: {})
    monkeypatch.setattr(
        module,
        "get_event_schedule",
        lambda *_: pd.DataFrame(
            {"EventName": ["A", "B"], "EventDate": [pd.Timestamp("2022-01-01")] * 2}
        ),
    )

    def event(**kwargs):
        if kwargs["event_name"] == "B":
            raise FastF1RateLimitError("500 calls/h")
        return {"target_race_pace": 90}

    monkeypatch.setattr(module, "_cached_event_row", event)
    with pytest.raises(FastF1RateLimitError):
        build_training_dataset([2022], "RED BULL RACING", "VER", "unused", "unused")
