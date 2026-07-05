"""The `TrainerConfig` type — settings for one parallel training run."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    import torch


class TrainerConfig(NamedTuple):
    """How the Trainer runs: actor fan-out, the learner's device, and the weight-sync /
    checkpoint cadences. Defaults suit a quick run; a real run overrides n_actors / steps
    / the cadences (see configs/train.yaml -> main.py)."""
    n_actors: int = 1                           # parallel actor processes
    steps: int | None = None                    # collection steps per actor (None = forever)
    base_seed: int = 0                          # actor i is seeded base_seed + i
    device: torch.device | None = None          # learner device (None -> auto-select)
    sync_every: int = 1_000                     # broadcast learner weights every N learner steps
    checkpoint_every: int = 10_000              # back up weights every N learner steps
    checkpoint_dir: Path = Path("checkpoints")  # where checkpoints are written
    queue_maxsize: int = 20_000                 # actor->buffer queue bound (macOS sem cap ~32767)
    buffer_capacity: int = 50_000               # replay buffer size (off-policy strategies)
