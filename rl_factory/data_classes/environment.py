"""The `Environment` protocol — the minimal environment interface the strategy drives.

A structural contract (not a base class): anything exposing a discrete `action_space` and the
`reset`/`step`/`seed`/`close` methods can be driven by the training strategies. Phrased in terms
of the env I/O primitives (`State`, `Action`) and the `StepResult` a step returns.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from rl_factory.data_classes.state import Action, State

if TYPE_CHECKING:  # annotation-only — keep this module free of heavy imports
    from gym.spaces import Discrete

    from rl_factory.data_classes.step_result import StepResult


class Environment(Protocol):
    """The minimal environment interface the strategy drives."""

    action_space: Discrete

    def reset(self) -> State: ...
    def step(self, action: Action) -> StepResult: ...
    def seed(self, seed: int) -> None: ...
    def close(self) -> None: ...
