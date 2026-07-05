"""The `Progress` type — rolling training bookkeeping, with a `log` method."""
from __future__ import annotations

import logging
from collections import deque
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from rl_factory.data_classes.step_result import StepResult

logger = logging.getLogger(__name__)


class Progress(NamedTuple):
    """Training bookkeeping: the in-progress episode, a rolling history of finished
    episodes, and the current log window's metric sums.

    All fields are mutable containers, so the methods mutate them in place — a
    NamedTuple can't reassign scalar fields, so even the in-progress episode is held
    in a 2-slot list `[reward, length]`. Build one with `Progress.create()`.
    """
    episode: list[float]            # [reward, length] of the in-progress episode
    recent_rewards: deque[float]    # finished-episode returns (rolling window)
    recent_lengths: deque[int]      # finished-episode lengths (rolling window)
    metric_sums: dict[str, float]   # agent metric sums, reset each log window
    metric_counts: dict[str, int]   # how many steps each metric was reported

    @classmethod
    def create(cls, window: int = 20) -> Progress:
        """Fresh bookkeeping with independent containers (no shared mutable defaults)."""
        return cls(
            episode=[0.0, 0.0],
            recent_rewards=deque(maxlen=window),
            recent_lengths=deque(maxlen=window),
            metric_sums={},
            metric_counts={},
        )

    def record(self, result: StepResult, metrics: dict[str, float] | None) -> None:
        """Fold one step's result and learning metrics into the bookkeeping."""
        self.episode[0] += result.reward
        self.episode[1] += 1
        if result.done:
            self.recent_rewards.append(self.episode[0])
            self.recent_lengths.append(int(self.episode[1]))
            self.episode[0], self.episode[1] = 0.0, 0.0

        if metrics:
            for key, value in metrics.items():
                self.metric_sums[key] = self.metric_sums.get(key, 0.0) + value
                self.metric_counts[key] = self.metric_counts.get(key, 0) + 1

    def log(self, step: int, total_steps: int) -> None:
        """Log rolling episode means and the window's metric means, then reset the window."""
        mean_reward = sum(self.recent_rewards) / len(self.recent_rewards) if self.recent_rewards else float("nan")
        mean_length = sum(self.recent_lengths) / len(self.recent_lengths) if self.recent_lengths else float("nan")
        # Each agent metric is averaged over the steps it was actually reported.
        metrics = "  ".join(f"{key}={self.metric_sums[key] / self.metric_counts[key]:.4f}" for key in self.metric_sums)
        logger.info(
            "step %6d/%d  mean_ep_reward=%.1f  mean_ep_len=%.0f  %s",
            step, total_steps, mean_reward, mean_length, metrics,
        )
        self.metric_sums.clear()
        self.metric_counts.clear()
