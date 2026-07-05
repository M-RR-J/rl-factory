"""`TrainStrategy` — the base class for a family of algorithms' collect-and-learn loop.

A strategy owns *how* experience is collected and learned from; the `Trainer` owns the
shared run loop (budget, checkpoint, logging) and drives any strategy through this interface.
The two concrete strategies live alongside this file:

  - `OffPolicyStrategy` (DQN): a vectorized env + replay buffer, shared Q-network.
  - `OnPolicyStrategy` (PPO): a vectorized env + on-policy rollout update.

Both now collect from a `VectorEnv` with one batched forward; they differ in what they learn
from (replay + TD vs. rollout + GAE), not in how they gather experience.

Subclasses implement `setup` / `step` / `weights` / `teardown`; the base only holds the
shared config and resolves the learner device.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from rl_factory.data_classes import TrainerConfig
from rl_factory.training.runtime import select_device

if TYPE_CHECKING:
    from rl_factory.data_classes.weights import StateDict


class TrainStrategy(ABC):
    """How a family of algorithms collects experience and learns from it."""

    def __init__(self, config: TrainerConfig = TrainerConfig()) -> None:
        self._config = config
        self._device = config.device or select_device()

    @abstractmethod
    def setup(self) -> None:
        """Build the long-lived pieces (actors / vec-env / learner) before the run loop."""

    @abstractmethod
    def step(self) -> tuple[int, dict[str, float]]:
        """Advance training one unit; return (env-steps done, scalar metrics)."""

    @abstractmethod
    def weights(self) -> StateDict:
        """The current learner weights (for checkpointing)."""

    @abstractmethod
    def teardown(self) -> None:
        """Tear down the pieces built in `setup` (terminate processes, close envs)."""
