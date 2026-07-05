"""The `AgentConfig` type — settings common to any agent."""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    import torch


class AgentConfig(NamedTuple):
    """Generic agent settings: where a (neural) agent's network runs, and how it explores.

    `epsilon` is the fixed ε-greedy exploration rate (0 = greedy); per-actor collection
    gives each actor its own epsilon. `device` is ignored by agents without a network.
    """
    device: torch.device | None = None
    epsilon: float = 0.0
