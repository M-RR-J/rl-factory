"""The `Wrapper` enum — the preprocessing wrappers, by name, in pipeline order.

A StrEnum so its members compare/serialize as their plain string ("skip", ...),
which is what the YAML config carries. "skip" is action-repeat (affects timing);
the other three shape the observation into the (num_stack, 84, 84) the CNN consumes.
"""
from __future__ import annotations

from enum import StrEnum


class Wrapper(StrEnum):
    """A preprocessing wrapper that can be applied or revoked."""
    SKIP = "skip"
    GRAY = "gray"
    RESIZE = "resize"
    FRAMESTACK = "framestack"
