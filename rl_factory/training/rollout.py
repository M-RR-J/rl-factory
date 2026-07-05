"""On-policy rollout storage + Generalized Advantage Estimation (GAE).

Shared on-policy infrastructure (used by `OnPolicyStrategy`) — the on-policy counterpart of the
generic `ReplayBuffer`, not tied to PPO specifically. Imports only numpy/torch (leaf module).

A `RolloutBuffer` accumulates one fixed-length segment of experience across the N parallel
envs — per step: the observation, the action taken, its log-prob and the value estimate
(both from the policy *at collection time*, which PPO needs for the clipped ratio), the
reward, the done flag, and the next observation. After the segment, `compute_advantages` scales
the extrinsic reward, optionally adds an intrinsic bonus (curiosity), and runs GAE (bootstrapping
from the value of the state after the last step), then `minibatches` flattens the (T·N)
samples and yields shuffled minibatches for PPO's K epochs. `transitions()` exposes the raw
(s, a, s', done) tuples an intrinsic-reward module needs, independent of GAE.
"""
from __future__ import annotations

from typing import Iterator, NamedTuple

import numpy as np
import torch


class RolloutBatch(NamedTuple):
    """One PPO minibatch (tensors on the learner's device)."""
    states: torch.Tensor        # (B, C, H, W) float32
    actions: torch.Tensor       # (B,) int64
    old_log_probs: torch.Tensor  # (B,) float32 — log π_old(a|s) at collection
    advantages: torch.Tensor    # (B,) float32 — GAE
    returns: torch.Tensor       # (B,) float32 — value target (advantage + value)


class Transitions(NamedTuple):
    """The rollout's raw (s, a, s', done) tuples, flattened to (T·N, ...) numpy — what an
    intrinsic-reward module (the ICM) reads to score curiosity and train, independent of GAE.
    `rewards` (the raw extrinsic reward) is optional — only trep's world model uses it (reward-to-go);
    the curiosity modules ignore it, and it defaults to None so their constructors need not pass it."""
    states: np.ndarray        # (T·N, C, H, W) uint8
    actions: np.ndarray       # (T·N,) int64
    next_states: np.ndarray   # (T·N, C, H, W) uint8
    dones: np.ndarray         # (T·N,) float32 — 1.0 on a terminal / auto-reset boundary
    rewards: np.ndarray | None = None   # (T·N,) float32 — raw extrinsic reward (trep only)

    def __len__(self) -> int:
        return len(self.actions)


def compute_gae(
    rewards: np.ndarray,        # (T, N)
    values: np.ndarray,         # (T, N)
    dones: np.ndarray,          # (T, N) — 1.0 if the step ended the episode
    last_values: np.ndarray,    # (N,) — V(s_T), the bootstrap for the step after the segment
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (advantages, returns), each (T, N). Standard GAE(λ), bootstrapped at the end.

    A `done` zeroes the bootstrap across that boundary, so advantages don't leak reward
    across episodes (each parallel env is independent)."""
    horizon, n_envs = rewards.shape
    advantages = np.zeros((horizon, n_envs), dtype=np.float32)
    last_advantage = np.zeros(n_envs, dtype=np.float32)
    next_values = last_values
    for t in reversed(range(horizon)):
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_values * nonterminal - values[t]
        last_advantage = delta + gamma * gae_lambda * nonterminal * last_advantage
        advantages[t] = last_advantage
        next_values = values[t]
    returns = advantages + values
    return advantages, returns


class FlatRollout(NamedTuple):
    """The stored segment flattened to (T·N, ...) numpy arrays — the pool `minibatches` samples
    from. Mirrors `RolloutBatch` field-for-field because a `RolloutBatch` is exactly a slice of
    this moved to device tensors (see `batch`); this side stays numpy on the CPU."""
    states: np.ndarray        # (T·N, C, H, W) uint8
    actions: np.ndarray       # (T·N,) int64
    log_probs: np.ndarray     # (T·N,) float32 — log π_old(a|s) at collection
    advantages: np.ndarray    # (T·N,) float32 — GAE
    returns: np.ndarray       # (T·N,) float32 — value target (advantage + value)

    def __len__(self) -> int:
        return len(self.actions)

    def batch(self, indices: np.ndarray, device: torch.device) -> RolloutBatch:
        """The samples at `indices` as a `RolloutBatch` of tensors on `device`."""
        return RolloutBatch(
            states=torch.as_tensor(self.states[indices], dtype=torch.float32, device=device),
            actions=torch.as_tensor(self.actions[indices], dtype=torch.int64, device=device),
            old_log_probs=torch.as_tensor(self.log_probs[indices], dtype=torch.float32, device=device),
            advantages=torch.as_tensor(self.advantages[indices], dtype=torch.float32, device=device),
            returns=torch.as_tensor(self.returns[indices], dtype=torch.float32, device=device),
        )


class RolloutBuffer:
    """Accumulates a T-step segment over N envs, then serves flattened PPO minibatches."""

    def __init__(self) -> None:
        self._states: list[np.ndarray] = []      # each (N, C, H, W) uint8
        self._actions: list[np.ndarray] = []     # each (N,) int64
        self._log_probs: list[np.ndarray] = []   # each (N,) float32
        self._values: list[np.ndarray] = []      # each (N,) float32
        self._rewards: list[np.ndarray] = []     # each (N,) float32 — raw extrinsic reward
        self._dones: list[np.ndarray] = []       # each (N,) float32
        self._next_states: list[np.ndarray] = [] # each (N, C, H, W) uint8
        self._flat: FlatRollout | None = None

    def add(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        log_probs: np.ndarray,
        values: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        next_states: np.ndarray,
    ) -> None:
        """Record one timestep across all N envs. `rewards` is the raw extrinsic reward — scaling
        and any intrinsic bonus are applied later in `compute_advantages`."""
        self._states.append(states)
        self._actions.append(actions)
        self._log_probs.append(log_probs)
        self._values.append(values)
        self._rewards.append(rewards)
        self._dones.append(dones.astype(np.float32))
        self._next_states.append(next_states)

    def transitions(self) -> Transitions:
        """The raw (s, a, s', done) tuples flattened to (T·N, ...) — for an intrinsic-reward
        module. Independent of `compute_advantages`, so it can be read *before* GAE (the bonus is
        needed as GAE's input)."""
        return Transitions(
            states=np.concatenate(self._states, axis=0),
            actions=np.concatenate(self._actions, axis=0),
            next_states=np.concatenate(self._next_states, axis=0),
            dones=np.concatenate(self._dones, axis=0),
            rewards=np.concatenate(self._rewards, axis=0).astype(np.float32),
        )

    def compute_advantages(
        self,
        last_values: np.ndarray,
        gamma: float,
        gae_lambda: float,
        reward_scale: float = 1.0,
        intrinsic: np.ndarray | None = None,
    ) -> None:
        """Shape the reward, run GAE over the segment, and flatten (T, N, ...) -> (T·N, ...).

        The reward fed to GAE is `reward_scale · extrinsic (+ intrinsic)`; `intrinsic` is an
        optional (T·N,) curiosity bonus (already η-scaled, done-masked) reshaped onto the
        segment. PPO passes only `reward_scale`; a curiosity learner also passes `intrinsic`."""
        rewards = np.asarray(self._rewards, dtype=np.float32) * reward_scale   # (T, N)
        if intrinsic is not None:
            rewards = rewards + intrinsic.reshape(rewards.shape)
        values = np.asarray(self._values, dtype=np.float32)     # (T, N)
        dones = np.asarray(self._dones, dtype=np.float32)       # (T, N)
        advantages, returns = compute_gae(
            rewards=rewards, values=values, dones=dones,
            last_values=last_values, gamma=gamma, gae_lambda=gae_lambda,
        )
        self._flat = FlatRollout(
            states=np.concatenate(self._states, axis=0),     # (T·N, C, H, W) uint8
            actions=np.concatenate(self._actions, axis=0),   # (T·N,)
            log_probs=np.concatenate(self._log_probs, axis=0),
            advantages=advantages.reshape(-1),               # (T·N,)
            returns=returns.reshape(-1),
        )

    def minibatches(self, num_minibatches: int, device: torch.device) -> Iterator[RolloutBatch]:
        """Yield `num_minibatches` shuffled minibatches as tensors on `device` (call once per epoch)."""
        if self._flat is None:
            raise RuntimeError("call compute_advantages() before minibatches()")
        indices = np.random.permutation(len(self._flat))
        for chunk in np.array_split(indices, num_minibatches):
            yield self._flat.batch(indices=chunk, device=device)
