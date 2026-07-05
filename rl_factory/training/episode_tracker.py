"""EpisodeTracker — per-env episode telemetry during vectorized collection.

Both strategies now drive N parallel envs and want the same running stats: each env's
return and max x-position, banked when its episode ends (with Mario's `flag_get`), then
folded into the step's metrics so the logs show progress. This holds that state for one
strategy across its collection steps; `flush_into` reports the episodes finished so far
and clears them for the next step.
"""
from __future__ import annotations

import numpy as np


class EpisodeTracker:
    """Accumulates per-env return / max-x and banks finished episodes for the metrics."""

    def __init__(self, n_envs: int) -> None:
        self._ep_return = np.zeros(n_envs, dtype=np.float32)   # running return per env
        self._ep_max_x = np.zeros(n_envs, dtype=np.float32)    # running max x_pos per env
        self._finished: list[tuple[float, float, float]] = []  # (return, max_x, flag) per episode

    def update(self, rewards: np.ndarray, dones: np.ndarray, infos: list[dict]) -> None:
        """Accumulate raw (unscaled) reward + max-x per env; on a done, bank it and reset."""
        self._ep_return += rewards
        for index, info in enumerate(infos):
            self._ep_max_x[index] = max(self._ep_max_x[index], info.get("x_pos", 0))
            if dones[index]:
                self._finished.append((
                    float(self._ep_return[index]),
                    float(self._ep_max_x[index]),
                    float(bool(info.get("flag_get", False))),
                ))
                self._ep_return[index] = 0.0
                self._ep_max_x[index] = 0.0

    def flush_into(self, metrics: dict[str, float]) -> None:
        """Fold the finished-episode stats into `metrics` (mean over episodes), then clear them."""
        if not self._finished:
            return
        returns, max_xs, flags = (np.asarray(column) for column in zip(*self._finished))
        metrics["ep_return"] = float(returns.mean())
        metrics["ep_max_x"] = float(max_xs.mean())
        metrics["flag_rate"] = float(flags.mean())
        self._finished.clear()
