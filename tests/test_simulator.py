from __future__ import annotations

from f1_strategy_lab.config.settings import SimulationConfig
from f1_strategy_lab.strategy.simulator import evaluate_strategies, generate_candidate_strategies


def test_strategy_simulation_returns_ranked_table() -> None:
    cfg = SimulationConfig(
        n_simulations=120,
        pit_loss_seconds=21.5,
        safety_car_probability=0.2,
        weather_uncertainty_seconds=0.2,
        traffic_uncertainty_seconds=0.2,
    )

    candidates = generate_candidate_strategies(total_laps=58, compounds=["SOFT", "MEDIUM", "HARD"])
    table = evaluate_strategies(
        candidates=candidates,
        total_laps=58,
        base_lap_time=90.5,
        degradation={"SOFT": 0.18, "MEDIUM": 0.12, "HARD": 0.08},
        fuel_load_proxy=0.9,
        traffic_index=0.5,
        rain_index=0.1,
        cfg=cfg,
        random_state=99,
    )

    assert not table.empty
    assert table.iloc[0]["strategy_score"] >= table.iloc[-1]["strategy_score"]
    assert {"strategy", "expected_race_time", "win_probability"}.issubset(table.columns)


def test_strategy_score_uses_race_time_and_variability() -> None:
    from f1_strategy_lab.config.settings import SimulationConfig
    from f1_strategy_lab.strategy.simulator import StrategyCandidate, evaluate_strategies

    result = evaluate_strategies(
        candidates=[StrategyCandidate("test", ["MEDIUM", "HARD"], [5])],
        total_laps=10,
        base_lap_time=90,
        degradation={"MEDIUM": 0.1, "HARD": 0.08},
        fuel_load_proxy=1,
        traffic_index=0,
        rain_index=0,
        cfg=SimulationConfig(n_simulations=10),
    ).iloc[0]
    assert (
        abs(result.strategy_score + result.expected_race_time + 0.02 * result.robustness_window)
        < 1e-8
    )


def test_championship_probabilities_are_not_fabricated() -> None:
    import pandas as pd
    from f1_strategy_lab.strategy.championship import project_championship

    result = project_championship(
        pd.DataFrame({"strategy_score": [-6000]}), "VER", "RED BULL RACING"
    )
    assert result["driver_title_probability"] is None
    assert result["constructors_title_probability"] is None


def test_candidate_order_does_not_change_simulation():
    from f1_strategy_lab.strategy.simulator import StrategyCandidate
    import pandas as pd

    candidates = [
        StrategyCandidate("A", ["MEDIUM", "HARD"], [5]),
        StrategyCandidate("B", ["SOFT", "HARD"], [4]),
    ]
    kwargs = dict(
        total_laps=10,
        base_lap_time=90,
        degradation={"MEDIUM": 0.1, "HARD": 0.08, "SOFT": 0.2},
        fuel_load_proxy=1,
        traffic_index=0.2,
        rain_index=0,
        cfg=SimulationConfig(n_simulations=10),
    )
    pd.testing.assert_frame_equal(
        evaluate_strategies(candidates, **kwargs),
        evaluate_strategies(list(reversed(candidates)), **kwargs),
    )


def test_tyre_age_resets_after_pit_lap():
    from f1_strategy_lab.strategy.simulator import StrategyCandidate, _tyre_cost

    wear, _ = _tyre_cost(
        StrategyCandidate("A", ["MEDIUM", "HARD"], [3]), 6, {"MEDIUM": 1, "HARD": 2}
    )
    assert wear == 9  # 0+1+2 on medium, then 0+2+4 on hard


def test_minimum_two_stops_and_no_invented_probabilities():
    candidates = generate_candidate_strategies(78, minimum_stops=2)
    assert candidates and all(len(c.pit_laps) == 2 for c in candidates)


def test_invalid_simulation_configuration_rejected():
    import pytest

    candidates = generate_candidate_strategies(10)
    with pytest.raises(ValueError, match="probability"):
        evaluate_strategies(candidates, 10, 90, {"MEDIUM": 0.1}, 1, 0, 0,
                            SimulationConfig(n_simulations=10, safety_car_probability=2))
    with pytest.raises(ValueError, match="minimum stops"):
        generate_candidate_strategies(58, minimum_stops=3)
    with pytest.raises(ValueError, match="two distinct"):
        generate_candidate_strategies(58, compounds=["SOFT"])


def test_qatar_grid_respects_full_race_stint_limit():
    candidates = generate_candidate_strategies(57, minimum_stops=2, max_stint_laps=25)
    assert candidates
    assert any(candidate.pit_laps == [7, 32] for candidate in candidates)
    for candidate in candidates:
        assert len(candidate.pit_laps) == 2
        bounds = [0] + candidate.pit_laps + [57]
        assert max(b - a for a, b in zip(bounds, bounds[1:])) <= 25


def test_impossible_stint_constraint_has_no_silent_plan():
    import pytest

    with pytest.raises(ValueError, match="No feasible"):
        generate_candidate_strategies(57, minimum_stops=2, max_stint_laps=10)


def test_fixed_wear_reference_is_independent_of_unused_compound():
    from f1_strategy_lab.strategy.simulator import StrategyCandidate

    kwargs = dict(
        candidates=[StrategyCandidate("hard", ["HARD"], [])],
        total_laps=58,
        base_lap_time=90.0,
        fuel_load_proxy=0.0,
        traffic_index=0.0,
        rain_index=0.0,
        cfg=SimulationConfig(n_simulations=20),
        reference_medium_degradation=0.005,
    )
    low = evaluate_strategies(degradation={"HARD": 0.01, "MEDIUM": 0.005}, **kwargs)
    high = evaluate_strategies(degradation={"HARD": 0.01, "MEDIUM": 0.09}, **kwargs)
    assert low.equals(high)


def test_clean_lap_times_sum_to_race_expectation_without_extra_costs():
    from f1_strategy_lab.strategy.simulator import StrategyCandidate, expected_clean_lap_times

    plan = StrategyCandidate("two_stints", ["MEDIUM", "HARD"], [5])
    wear = {"MEDIUM": 0.09, "HARD": 0.03}
    laps = expected_clean_lap_times(plan, 12, 91.0, wear, 0.005)
    cfg = SimulationConfig(n_simulations=100_000, pit_loss_seconds=0, safety_car_probability=0,
                           weather_uncertainty_seconds=0, traffic_uncertainty_seconds=0)
    expected = evaluate_strategies(
        [plan], 12, 91.0, wear, 0, 0, 0, cfg, reference_medium_degradation=0.005
    ).iloc[0].expected_race_time
    assert len(laps) == 12
    assert abs(laps.sum() - expected) < 0.01
