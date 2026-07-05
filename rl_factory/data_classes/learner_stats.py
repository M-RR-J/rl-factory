"""The `LearnerStats` type — rolling training bookkeeping, with a `log` method.

The learner-side counterpart of `Progress` (the actor side): it tracks run throughput and
the windowed mean of whatever scalar metrics the strategy reports (DQN: `loss`; PPO:
`policy_loss`, `value_loss`, `entropy`, `approx_kl`, `ep_return`, `ep_max_x`, ...). Like
Progress, the windowed containers are mutable so the methods mutate in place — a NamedTuple
can't reassign its fields. Build one with `LearnerStats.create()`.
"""
from __future__ import annotations

import logging
import time
from typing import NamedTuple

logger = logging.getLogger(__name__)


class LearnerStats(NamedTuple):
    """Throughput (env-steps/s since start) and per-metric means over the current log window."""
    start_time: float        # monotonic time the run began (read-only -> steps/s)
    sums: dict[str, float]   # metric -> sum over the window
    counts: dict[str, int]   # metric -> number of reports in the window

    @classmethod
    def create(cls) -> LearnerStats:
        """Fresh stats, timing from now."""
        return cls(start_time=time.monotonic(), sums={}, counts={})

    def record(self, metrics: dict[str, float]) -> None:
        """Fold one update's metrics into the window (missing/empty is a no-op)."""
        for key, value in metrics.items():
            self.sums[key] = self.sums.get(key, 0.0) + value
            self.counts[key] = self.counts.get(key, 0) + 1

    def log(self, step: int) -> None:
        """Log throughput and the window's metric means at `step` env-steps; reset the window."""
        elapsed = time.monotonic() - self.start_time
        rate = step / elapsed if elapsed > 0 else 0.0
        means = "  ".join(f"{key}={self.sums[key] / self.counts[key]:.4f}" for key in sorted(self.sums))
        logger.info("step %9d  %5.0f steps/s  %s", step, rate, means)
        self.sums.clear()
        self.counts.clear()
