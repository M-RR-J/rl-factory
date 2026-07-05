"""The `EpisodeResult` type — summary of a single finished episode."""
from __future__ import annotations

from typing import NamedTuple


class EpisodeResult(NamedTuple):
    """Summary of a single finished episode."""
    reward: float
    max_x: int
    length: int
    flag: bool
