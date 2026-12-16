from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from f1_strategy_lab.config.settings import SimulationConfig

FRESH_TYRE_OFFSET = {"SOFT": -0.5, "MEDIUM": 0.0, "HARD": 0.4}


@dataclass(slots=True)
class StrategyCandidate:
    name: str
    compounds: list[str]
    pit_laps: list[int]


def generate_candidate_strategies(
    total_laps: int, compounds: list[str] | None = None, minimum_stops: int = 1,
    max_stint_laps: int | None = None,
) -> list[StrategyCandidate]:
    if total_laps < 6:
        raise ValueError("Race must contain at least six laps")
    if minimum_stops not in (1, 2):
        raise ValueError("Candidate grid supports one or two minimum stops")
    if max_stint_laps is not None and max_stint_laps < 1:
        raise ValueError("Maximum stint length must be positive")
    unique = list(dict.fromkeys(c.upper() for c in (compounds or ["SOFT", "MEDIUM", "HARD"])))
    if not set(unique) <= {"SOFT", "MEDIUM", "HARD"}:
        raise ValueError("Only dry compound simulation is supported")
    if len(unique) < 2:
        raise ValueError("Dry strategy grid requires at least two distinct compounds")
    if max_stint_laps is None:
        one_stop = [int(total_laps * f) for f in (0.25, 0.35, 0.45, 0.55, 0.65)]
        two_stop = [(int(total_laps * first), int(total_laps * second))
                    for first in (0.2, 0.3, 0.4) for second in (0.55, 0.65, 0.75)]
    else:
        one_stop = [lap for lap in range(1, total_laps)
                    if max(lap, total_laps - lap) <= max_stint_laps]
        two_stop = [(p1, p2) for p1, p2 in combinations(range(1, total_laps), 2)
                    if max(p1, p2 - p1, total_laps - p2) <= max_stint_laps]
    out = []
    for a in unique:
        for b in unique:
            if a != b and minimum_stops <= 1:
                for pit in one_stop:
                    out.append(StrategyCandidate(f"ONE_STOP_{a}_{b}_L{pit}", [a, b], [pit]))
            for c in unique:
                if len({a, b, c}) < 2:
                    continue
                for p1, p2 in two_stop:
                    if 0 < p1 < p2 < total_laps:
                        out.append(StrategyCandidate(
                            f"TWO_STOP_{a}_{b}_{c}_L{p1}_{p2}", [a, b, c], [p1, p2]
                        ))
    candidates = list({c.name: c for c in out}.values())
    if not candidates:
        raise ValueError("No feasible candidates for the supplied race constraints")
    return candidates


def _compound_for_lap(strategy: StrategyCandidate, lap: int) -> str:
    return strategy.compounds[sum(lap > pit for pit in strategy.pit_laps)]


def _tyre_cost(
    strategy: StrategyCandidate, total_laps: int, degradation: dict[str, float]
) -> tuple[float, float]:
    pits = strategy.pit_laps
    if (
        len(strategy.compounds) != len(pits) + 1
        or pits != sorted(set(pits))
        or any(p <= 0 or p >= total_laps for p in pits)
    ):
        raise ValueError("Pit laps must be unique, ordered and inside the race")
    if not set(strategy.compounds) <= {"SOFT", "MEDIUM", "HARD"}:
        raise ValueError("Wet compounds require a separate crossover model")
    wear = offset = 0.0
    # Relative fresh-tyre offsets are explicit research assumptions, not fitted grip.
    for start, end, compound in zip([0] + pits, pits + [total_laps], strategy.compounds):
        length = end - start
        wear += max(0, degradation.get(compound, 0.1)) * length * (length - 1) / 2
        offset += FRESH_TYRE_OFFSET[compound] * length
    return wear, offset


def _reference_wear_per_lap(total_laps: int, medium_rate: float) -> float:
    return medium_rate * (total_laps / 2 - 1) / 2


def expected_clean_lap_times(
    candidate: StrategyCandidate,
    total_laps: int,
    base_lap_time: float,
    degradation: dict[str, float],
    reference_medium_degradation: float,
) -> np.ndarray:
    """Expected pace per lap, excluding pit loss, starts and neutralisations."""
    _tyre_cost(candidate, total_laps, degradation)
    clean_pace = base_lap_time - _reference_wear_per_lap(total_laps, reference_medium_degradation)
    return np.concatenate([
        clean_pace + FRESH_TYRE_OFFSET[compound]
        + max(0, degradation.get(compound, 0.1)) * np.arange(end - start)
        for start, end, compound in zip(
            [0] + candidate.pit_laps, candidate.pit_laps + [total_laps], candidate.compounds
        )
    ])


def evaluate_strategies(
    candidates: list[StrategyCandidate],
    total_laps: int,
    base_lap_time: float,
    degradation: dict[str, float],
    fuel_load_proxy: float,
    traffic_index: float,
    rain_index: float,
    cfg: SimulationConfig,
    random_state: int = 42,
    reference_medium_degradation: float | None = None,
) -> pd.DataFrame:
    if not candidates or cfg.n_simulations < 2 or not np.isfinite(base_lap_time) or base_lap_time <= 0:
        raise ValueError("Finite pace, candidates and at least two simulations are required")
    if total_laps < 6 or not isinstance(total_laps, int):
        raise ValueError("Race distance must be an integer of at least six laps")
    if not 0 <= cfg.safety_car_probability <= 1:
        raise ValueError("Safety car probability must be between zero and one")
    if any(not np.isfinite(v) or v < 0 for v in (
        cfg.pit_loss_seconds, cfg.weather_uncertainty_seconds,
        cfg.traffic_uncertainty_seconds, fuel_load_proxy, traffic_index, rain_index,
    )):
        raise ValueError("Simulation costs and uncertainty inputs must be finite and nonnegative")
    if len({c.name for c in candidates}) != len(candidates):
        raise ValueError("Candidate names must be unique")
    if any(not np.isfinite(v) or v < 0 for v in degradation.values()):
        raise ValueError("Degradation must be finite; use explicit defaults for missing estimates")
    rng = np.random.default_rng(random_state)
    n = cfg.n_simulations
    # Every candidate sees the same sampled race: ranking is independent of list order.
    uncertainty = np.hypot(cfg.weather_uncertainty_seconds, cfg.traffic_uncertainty_seconds)
    uncertainty *= (
        1 + 0.1 * max(0, traffic_index) + 0.25 * max(0, rain_index) + 0.05 * max(0, fuel_load_proxy)
    )
    noise = rng.normal(0, uncertainty * np.sqrt(total_laps), n)
    wear_scale = rng.lognormal(-0.5 * 0.15**2, 0.15, n)
    safety_start = rng.integers(1, total_laps + 1, n)
    safety_active = rng.random(n) < cfg.safety_car_probability
    safety_duration = rng.integers(3, 7, n)
    pit_factor = rng.uniform(0.55, 0.75, n)
    # The pace target already includes normal fuel/tyre load. Centre wear on a
    # fixed reference so it isn't counted twice in absolute race-time estimates.
    reference_rate = (
        degradation.get("MEDIUM", 0.1)
        if reference_medium_degradation is None
        else reference_medium_degradation
    )
    if not np.isfinite(reference_rate) or reference_rate < 0:
        raise ValueError("Reference medium degradation must be finite and nonnegative")
    reference_wear = _reference_wear_per_lap(total_laps, reference_rate) * total_laps
    rows = []
    for candidate in candidates:
        wear, offset = _tyre_cost(candidate, total_laps, degradation)
        samples = base_lap_time * total_laps + (wear - reference_wear) * wear_scale + offset + noise
        for pit in candidate.pit_laps:
            under_sc = (
                safety_active & (pit >= safety_start) & (pit < safety_start + safety_duration)
            )
            samples = samples + cfg.pit_loss_seconds * np.where(under_sc, pit_factor, 1.0)
        expected = float(samples.mean())
        p10, p90 = np.percentile(samples, [10, 90])
        spread = float(p90 - p10)
        rows.append(
            {
                "strategy": candidate.name,
                "stops": len(candidate.pit_laps),
                "compounds": "->".join(candidate.compounds),
                "pit_laps": ",".join(map(str, candidate.pit_laps)),
                "expected_race_time": expected,
                "p10_time": float(p10),
                "p90_time": float(p90),
                "robustness_window": spread,
                "win_probability": np.nan,
                "strategy_score": -expected - 0.02 * spread,
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(
            ["strategy_score", "expected_race_time", "strategy"], ascending=[False, True, True]
        )
        .reset_index(drop=True)
    )
