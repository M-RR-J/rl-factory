"""The Agent interface — a *policy*: given states, pick actions.

An Agent only decides actions. It does **not** store transitions or learn — that's
the strategy's and Learner's job (see training/off_policy.py, data_classes/learner.py). Acting is
always *batched*: one `act(states)` call decides an action for each of N parallel envs (a single
GPU forward), and evaluation acts on one state by passing a batch of one. Each policy owns its
own rule — a value-based policy (DQN) acts ε-greedily over its argmax; a stochastic policy (PPO)
samples from π.

Policies align on what `act` returns via the `Prediction` protocol (see prediction.py): `Agent`
is generic over that output type, so each concrete agent binds exactly what its `act` yields.
Concrete agents also implement how to load/return their `weights` (so an actor can sync from a
learner).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Generic

import numpy as np

from rl_factory.data_classes.agent_config import AgentConfig
from rl_factory.data_classes.prediction import TPrediction

if TYPE_CHECKING:  # annotation-only — keep this module free of heavy (torch) imports
    from gym.spaces import Discrete


class Agent(ABC, Generic[TPrediction]):
    """A policy: map a batch of states to a batch of actions (+ any extras the learner needs).

    The fixed exploration rate and device live in `AgentConfig`. Acting is batched and unified:
    a single `act(states, epsilons)` serves both collection (N envs) and evaluation (a batch of
    one). Value-based policies read the per-env `epsilons`; a stochastic policy ignores them and
    explores by sampling from π.
    """

    def __init__(self, action_space: Discrete, config: AgentConfig = AgentConfig()) -> None:
        self._action_space = action_space
        self._config = config

    @abstractmethod
    def act(self, states: np.ndarray, epsilons: np.ndarray | None = None) -> TPrediction:
        """Pick actions for a *batch* of states — the single entry point for both collection
        and evaluation (act on one state by passing a batch of one).

        `states` is (N, C, H, W). `epsilons` is an optional (N,) per-env exploration rate for
        value-based policies; `None` means greedy (used at evaluation). Stochastic policies
        (PPO) ignore `epsilons` and sample from π. Returns a `Prediction` whose `.actions` is
        (N,), possibly carrying extra per-step arrays (log-probs, values)."""
        ...

    @property
    def epsilon(self) -> float:
        """The agent's fixed exploration rate."""
        return self._config.epsilon

    @abstractmethod
    def load_weights(self, weights: Any) -> None:
        """Sync the policy's parameters (e.g. from the learner)."""
        ...

    @abstractmethod
    def weights(self) -> Any:
        """The policy's current parameters (to publish or checkpoint)."""
        ...
