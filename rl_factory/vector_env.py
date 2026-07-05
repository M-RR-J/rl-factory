"""VectorEnv — N environments stepped in parallel across worker processes (SubprocVecEnv).

The on-policy counterpart of the DQN actors: instead of autonomous actors that infer and
push transitions, each worker here is a *remote env* — it only steps when told and returns
the result, so policy inference stays central and batched (one GPU forward over all N envs).
Workers auto-reset on episode end, returning the first observation of the next episode (with
the terminal step's `info` preserved, so episode stats are recorded correctly).
"""
from __future__ import annotations

import multiprocessing as mp
from typing import Any, Callable

import numpy as np

EnvBuilder = Callable[[], Any]


def _worker(remote: Any, build_env: EnvBuilder, seed: int) -> None:
    """One env, driven over a pipe: ('step', action) | ('reset', None) | ('close', None)."""
    env = build_env()
    env.seed(seed=seed)
    try:
        while True:
            command, data = remote.recv()
            if command == "step":
                result = env.step(action=data)
                # Auto-reset: hand back the next episode's first obs, but keep the terminal
                # info (x_pos, flag_get) so the collector can record the finished episode.
                obs = env.reset() if result.done else result.state
                remote.send((obs, result.reward, result.done, result.info))
            elif command == "reset":
                remote.send(env.reset())
            elif command == "close":
                env.close()
                break
    finally:
        remote.close()


class VectorEnv:
    """Runs `n_envs` envs in parallel worker processes; steps them with one batch of actions."""

    def __init__(self, build_env: EnvBuilder, n_envs: int, base_seed: int = 0) -> None:
        context = mp.get_context("spawn")
        self._remotes: list[Any] = []
        self._processes: list[mp.Process] = []
        for index in range(n_envs):
            parent_conn, child_conn = context.Pipe()
            process = context.Process(
                target=_worker,
                args=(child_conn, build_env, base_seed + index),
                name=f"env{index}",
                daemon=True,
            )
            process.start()
            child_conn.close()   # the parent keeps only its end
            self._remotes.append(parent_conn)
            self._processes.append(process)
        self._n_envs = n_envs

    @property
    def num_envs(self) -> int:
        return self._n_envs

    def reset(self) -> np.ndarray:
        """Reset all envs; return stacked observations (N, C, H, W)."""
        for remote in self._remotes:
            remote.send(("reset", None))
        return np.stack([remote.recv() for remote in self._remotes])

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        """Step every env with its action; return (obs (N,...), rewards (N,), dones (N,), infos)."""
        for remote, action in zip(self._remotes, actions):
            remote.send(("step", int(action)))
        observations, rewards, dones, infos = zip(*(remote.recv() for remote in self._remotes))
        return (
            np.stack(observations),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(dones, dtype=np.bool_),
            list(infos),
        )

    def close(self) -> None:
        for remote in self._remotes:
            remote.send(("close", None))
        for process in self._processes:
            process.join()
