"""The `StepResult` type — one environment transition returned by step()."""
from __future__ import annotations

from typing import Any, NamedTuple

from rl_factory.data_classes.state import State


class StepResult(NamedTuple):
    """One environment transition. Unpack it, or use the field names."""
    state: State
    reward: float
    done: bool
    info: dict[str, Any]
