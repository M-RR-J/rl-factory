"""OffPolicyStrategy — synchronous vectorized collection + replay learning (DQN).

Drives a `VectorEnv` of N parallel envs from one process, sharing a single Q-network between
acting and learning (no weight broadcast — the learner's TD updates are exactly what the agent
acts with next). Each `step()` takes one batched ε-greedy action across all N envs (one GPU
forward), stores the N transitions in the replay buffer, then runs one learner step per new
transition (the learner self-gates warm-up / train-every / target-sync).

Off-policy is what lets acting and learning stay decoupled: the ε-greedy *behavior* policy that
collects differs from the greedy *target* policy that's learned, so exploration is a separate
mechanism. Each env carries its own fixed ε across a spectrum (exploratory → near-greedy),
preserving Ape-X's exploration diversity without any actor processes. Model-agnostic: the
builders supply env / agent / learner (the random baseline passes no learner and just collects).
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable

import numpy as np

from rl_factory.data_classes import ReplayBuffer, TrainerConfig, Transition
from rl_factory.vector_env import VectorEnv
from rl_factory.training.episode_tracker import EpisodeTracker
from rl_factory.training.strategy import TrainStrategy

if TYPE_CHECKING:
    import torch

    from rl_factory.data_classes import Agent, Environment, Learner
    from rl_factory.data_classes.weights import StateDict

logger = logging.getLogger(__name__)

EnvBuilder = Callable[[], "Environment"]
AgentBuilder = Callable[["Environment", float, "torch.device"], "Agent"]
LearnerBuilder = Callable[["Agent", "ReplayBuffer", "torch.device"], "Learner"]


class OffPolicyStrategy(TrainStrategy):
    """Vectorized-env collection + replay learning over a shared Q-network (the DQN loop)."""

    def __init__(
        self,
        build_env: EnvBuilder,
        build_agent: AgentBuilder,
        build_learner: LearnerBuilder | None = None,
        config: TrainerConfig = TrainerConfig(),
    ) -> None:
        super().__init__(config)
        self._build_env = build_env
        self._build_agent = build_agent
        self._build_learner = build_learner
        self._vec_env: VectorEnv | None = None
        self._agent: Agent | None = None
        self._learner: Learner | None = None
        self._buffer: ReplayBuffer | None = None    # only built when there's a learner
        self._states: np.ndarray | None = None
        self._epsilons: np.ndarray | None = None    # fixed per-env exploration spectrum
        self._tracker: EpisodeTracker | None = None

    def setup(self) -> None:
        env = self._build_env()                       # one throwaway env to size the net
        self._agent = self._build_agent(env, 0.0, self._device)   # owns the (shared) net; acts
        if self._build_learner is not None:
            self._buffer = ReplayBuffer(capacity=self._config.buffer_capacity)
            self._learner = self._build_learner(self._agent, self._buffer, self._device)
        env.close()
        n_envs = self._config.n_actors
        self._epsilons = self._epsilon_spectrum(n_envs=n_envs)
        logger.info("off-policy: %d vec-env(s); learner=%s on %s; ε=%s",
                    n_envs, type(self._learner).__name__ if self._learner else None,
                    self._device, np.array2string(self._epsilons, precision=2))
        self._vec_env = VectorEnv(build_env=self._build_env, n_envs=n_envs, base_seed=self._config.base_seed)
        self._states = self._vec_env.reset()
        self._tracker = EpisodeTracker(n_envs=n_envs)

    def step(self) -> tuple[int, dict[str, float]]:
        actions = self._agent.act(self._states, self._epsilons).actions
        next_states, rewards, dones, infos = self._vec_env.step(actions)
        self._store(states=self._states, actions=actions, rewards=rewards, next_states=next_states, dones=dones)
        self._tracker.update(rewards=rewards, dones=dones, infos=infos)
        self._states = next_states

        metrics = self._learn(n_transitions=len(actions))
        self._tracker.flush_into(metrics)
        return len(actions), metrics

    def weights(self) -> StateDict:
        return self._learner.weights() if self._learner is not None else {}

    def teardown(self) -> None:
        if self._vec_env is not None:
            self._vec_env.close()

    def _store(
        self, states: np.ndarray, actions: np.ndarray, rewards: np.ndarray,
        next_states: np.ndarray, dones: np.ndarray,
    ) -> None:
        """Push the N transitions from this batched step into the replay buffer (if learning).

        On a done, `next_states[i]` is the auto-reset env's first obs, not the terminal frame —
        harmless, since the TD target masks the bootstrap with (1 - done). True rewards are
        stored; the learner clips them when forming the target."""
        if self._buffer is None:
            return
        for index in range(len(actions)):
            self._buffer.push(Transition(
                state=states[index], action=int(actions[index]), reward=float(rewards[index]),
                next_state=next_states[index], done=bool(dones[index]),
            ))

    def _learn(self, n_transitions: int) -> dict[str, float]:
        """One learner step per new transition (the learner self-gates the DQN schedule)."""
        if self._learner is None:
            return {}
        losses = [metrics.loss for _ in range(n_transitions) if (metrics := self._learner.learn()) is not None]
        return {"loss": sum(losses) / len(losses)} if losses else {}

    @staticmethod
    def _epsilon_spectrum(n_envs: int, eps_base: float = 0.4, eps_alpha: float = 7.0) -> np.ndarray:
        """Ape-X per-env ε spectrum: ε_i = eps_base ** (1 + i/(N-1)·eps_alpha), from
        exploratory (env 0) to near-greedy. With one env, ε = eps_base."""
        if n_envs == 1:
            return np.array([eps_base])
        exponents = 1.0 + np.arange(n_envs) / (n_envs - 1) * eps_alpha
        return eps_base ** exponents
