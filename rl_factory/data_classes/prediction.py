"""The `Prediction` protocol — what an agent's `act` returns for a batch of states.

A structural contract shared by every policy: the output is a NamedTuple whose first field is
always `actions`, so any caller can read `.actions` regardless of which policy produced it.
Each concrete agent declares its own output type next to itself — a value-based policy returns
just the actions (DQN's `DQNActionBatch`), an actor-critic returns more (PPO's `PPOActionBatch`
adds the log-probs and value estimates its learner needs). `Agent` is generic over this type
(`TPrediction`), so each agent binds exactly what its `act` yields.
"""
from __future__ import annotations

from typing import Protocol, TypeVar

import numpy as np
from numpy.typing import NDArray


class Prediction(Protocol):
    """What `act` returns for a batch of states — at least the chosen actions.

    A structural contract, not a base class: any NamedTuple whose first field is
    `actions` satisfies it (DQN's `DQNActionBatch`, PPO's `PPOActionBatch`). `Agent` is
    generic over the concrete output, and every caller can rely on reading `.actions`
    regardless of which policy produced it.
    """

    actions: NDArray[np.int64]   # (N,) chosen action per env


# The generic policy-output type: every concrete Agent binds this to its own NamedTuple.
TPrediction = TypeVar("TPrediction", bound=Prediction)
