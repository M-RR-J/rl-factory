"""The `Batch` type — a sampled minibatch of transitions, as device tensors."""
from __future__ import annotations

from typing import NamedTuple

import torch


class Batch(NamedTuple):
    """A sampled minibatch, as device tensors ready for the TD update."""
    states: torch.Tensor       # (B, 4, 84, 84) float32
    actions: torch.Tensor      # (B,) int64
    rewards: torch.Tensor      # (B,) float32
    next_states: torch.Tensor  # (B, 4, 84, 84) float32
    dones: torch.Tensor        # (B,) float32 — 1.0 if next_state is terminal
