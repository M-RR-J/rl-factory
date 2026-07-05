"""The `PreprocessConfig` type — how to build the env's observation pipeline."""
from __future__ import annotations

from typing import Collection, NamedTuple


class PreprocessConfig(NamedTuple):
    """How to build the env's observation pipeline. Grouped so new knobs are added
    here (one field) instead of widening MarioEnvironment's signature each time."""
    frame_size: int = 84               # resize target (square)
    num_stack: int = 4                 # frames stacked for motion
    skip: int = 4                      # action-repeat / frames per decision
    revoke: Collection[str] = ()       # wrappers to skip (see data_classes.wrapper.Wrapper)
