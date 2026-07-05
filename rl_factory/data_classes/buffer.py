"""Experience replay — the buffer that makes DQN stable.

Gameplay frames arrive in a highly correlated stream (consecutive Mario frames
are nearly identical). Training a network on that stream directly diverges. The
replay buffer stores every transition `(s, a, r, s_next, done)` in a circular
buffer and hands back **random minibatches**, which:

  - **decorrelates** the samples (the gradient sees a spread of situations), and
  - lets each transition be **reused** many times (far more data-efficient).

States are kept as uint8 (the raw (4, 84, 84) frame stack, ~28 KB each) so a
100k buffer is ~5.6 GB rather than ~22 GB in float32. They are converted to
float on the device only at sample time, inside the training step.
"""
from __future__ import annotations

import random
from collections import deque

import numpy as np
import torch

from rl_factory.data_classes.batch import Batch
from rl_factory.data_classes.transition import Transition


class ReplayBuffer:
    """A fixed-capacity circular buffer of transitions."""

    def __init__(self, capacity: int = 100_000) -> None:
        # deque(maxlen=...) is the circular buffer: appends past capacity evict
        # the oldest transition automatically.
        self._buffer: deque[Transition] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self._buffer)

    def push(self, transition: Transition) -> None:
        """Store one transition."""
        self._buffer.append(transition)

    def sample(self, batch_size: int, device: torch.device) -> Batch:
        """Draw a uniformly random minibatch as float tensors on `device`."""
        transitions = random.sample(self._buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*transitions)

        # np.stack the uint8 arrays once, then move to the device as float — much
        # faster than building a tensor per item. Pixels stay in [0, 255]; the
        # network normalizes to [0, 1] in its forward pass.
        return Batch(
            states=torch.as_tensor(np.stack(states), dtype=torch.float32, device=device),
            actions=torch.as_tensor(actions, dtype=torch.int64, device=device),
            rewards=torch.as_tensor(rewards, dtype=torch.float32, device=device),
            next_states=torch.as_tensor(np.stack(next_states), dtype=torch.float32, device=device),
            dones=torch.as_tensor(dones, dtype=torch.float32, device=device),
        )
