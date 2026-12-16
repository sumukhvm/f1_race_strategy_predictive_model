from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(slots=True)
class ContingencyRankResult:
    ranked: pd.DataFrame
    metrics: dict[str, float]


class ContingencyRanker:
    """Rank directly by worst-case scenario regret; no self-generated ML labels."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state

    def rank(self, table: pd.DataFrame) -> ContingencyRankResult:
        work = table.drop_duplicates("strategy").copy()
        columns = [
            c for c in work if c.endswith("_strategy_score") and c != "baseline_strategy_score"
        ]
        if not columns or work.empty:
            raise ValueError("Scenario scores are required")
        scores = work[columns]
        regrets = scores.max(axis=0) - scores
        work["worst_case_regret_sec"] = regrets.max(axis=1)
        work["contingency_rank_score"] = -work["worst_case_regret_sec"]
        work["preferred_scenario"] = regrets.idxmin(axis=1).str.removesuffix("_strategy_score")
        return ContingencyRankResult(
            work.sort_values(
                ["contingency_rank_score", "baseline_strategy_score", "strategy"],
                ascending=[False, False, True],
            ).reset_index(drop=True),
            {"scenario_count": float(len(columns))},
        )
