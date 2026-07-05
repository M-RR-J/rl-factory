"""Runtime helpers shared by the training pieces: device selection and seeding."""
from __future__ import annotations

import random
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from rl_factory.data_classes import Environment


def select_device() -> torch.device:
    """Prefer CUDA, then Apple MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and Torch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def seed_run(seed: int, env: Environment) -> None:
    """Seed everything for one run — globals (net init + exploration) and the env.

    Called at the start of an actor's run, with a distinct seed per actor so each
    explores its own way.
    """
    seed_everything(seed=seed)
    env.seed(seed=seed)
