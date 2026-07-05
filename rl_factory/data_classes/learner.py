"""The Learner interface — the non-agentic trainer.

A Learner owns the *live* model (the source of truth for weights), samples from a
replay buffer, and improves the model. It never touches an environment — the agent
does the acting; the learner only learns and serves weights. Off-policy the two share
one net, so the agent acts with the learner's latest updates directly.

`Learner` is generic over the `Metrics` its `learn` reports (`TMetrics`), so each concrete
learner binds exactly the scalars it logs (DQN's `DQNMetrics`, PPO's `PPOMetrics`).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Generic

from rl_factory.data_classes.metrics import TMetrics

if TYPE_CHECKING:  # annotation-only — keeps this module free of the torch import
    from rl_factory.data_classes.weights import StateDict


class Learner(ABC, Generic[TMetrics]):
    """Trains a model from collected experience and publishes its weights."""

    @abstractmethod
    def learn(self) -> TMetrics | None:
        """Do one unit of learning from freshly collected experience; return its metrics, or
        None if this call did no update (e.g. DQN's warm-up / train-every gate). Off-policy
        learners self-gate and take no args; on-policy learners receive the rollout to learn from."""
        ...

    @abstractmethod
    def weights(self) -> StateDict:
        """The current model parameters — checkpointed and loaded into an eval agent."""
        ...
