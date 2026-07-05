"""Checkpointer — backs up the learner's weights to disk during a training run.

Periodically (and once more at the end) the Trainer hands the learner's current
weights here. Each save writes a numbered file `checkpoint_<step>.pt` plus a rolling
`latest.pt`, so a crashed or stopped run leaves a recoverable artifact and evaluation
can always load the freshest weights. Weights arrive already on CPU (see
`DQNLearner.weights`), so the saved file loads on any device.

The directory is gitignored (see `checkpoints/` in .gitignore).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)


class Checkpointer:
    """Writes learner weights to a directory: a numbered backup plus a rolling `latest.pt`."""

    def __init__(self, directory: Path = Path("checkpoints")) -> None:
        self._directory = directory
        directory.mkdir(parents=True, exist_ok=True)

    def save(self, weights: Any, step: int) -> Path:
        """Write `checkpoint_<step>.pt` and refresh `latest.pt`; return the numbered path."""
        path = self._directory / f"checkpoint_{step:08d}.pt"
        torch.save(obj=weights, f=path)
        torch.save(obj=weights, f=self._directory / "latest.pt")
        logger.info("saved checkpoint %s (step %d)", path, step)
        return path
