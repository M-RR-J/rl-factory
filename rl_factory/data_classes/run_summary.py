"""The `RunSummary` type — aggregate results of a run (one or more episodes)."""
from __future__ import annotations

from typing import NamedTuple

from rl_factory.data_classes.episode_result import EpisodeResult


class RunSummary(NamedTuple):
    """Aggregate results of a run (one or more episodes)."""
    episodes: list[EpisodeResult]
    score: float           # mean max_x — the headline number
    mean_reward: float
    completion_rate: float
