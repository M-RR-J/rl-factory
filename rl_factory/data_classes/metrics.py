"""The `Metrics` protocol — the scalar training stats a learner reports each update.

The learner-side analogue of `Prediction`: a structural contract shared by every learner's
per-update output. Each learner declares its own NamedTuple of named floats next to itself —
a value-based learner reports just the TD `loss` (DQN's `DQNMetrics`), an actor-critic reports
its loss breakdown (PPO's `PPOMetrics`: policy/value/entropy/approx-kl). `Learner` is generic
over this type (`TMetrics`), so each learner binds exactly what its `learn` yields.

Naming them (a NamedTuple, not a bare dict) buys the reader a field to right-click and a type
to check; the strategy then folds them into the run's log via `as_dict()`, which keeps the
`Trainer` generic over *which* learner produced them.
"""
from __future__ import annotations

from typing import Protocol, TypeVar


class Metrics(Protocol):
    """One learner update's scalar metrics — a NamedTuple of named floats.

    A structural contract, not a base class: any NamedTuple of floats that exposes `as_dict`
    satisfies it. `Learner` is generic over the concrete type, and the strategy logs it
    uniformly through `as_dict()` regardless of which learner produced it.
    """

    def as_dict(self) -> dict[str, float]:
        """This update's metrics as a plain `{name: value}` dict, for merging into the log."""
        ...


# The generic learner-metrics type: every concrete Learner binds this to its own NamedTuple.
TMetrics = TypeVar("TMetrics", bound=Metrics)
