"""OnPolicyStrategy — synchronous vectorized rollouts driving an on-policy learner.

Drives a `VectorEnv` of N parallel envs from one process: each `step()` collects a
`rollout_length` segment (one *batched* GPU forward per timestep samples actions for all N
envs and records their log-probs + values), bootstraps the value of the final state, then hands
the raw rollout to the learner. A single `Agent` does the acting and the learner shares
its net, so there's no weight broadcast — the next rollout simply uses the just-updated net.
Episode returns / max-x are tracked from the env infos so progress is visible in the logs.

The strategy is deliberately model-agnostic: it *collects* experience and delegates the whole
"rollout -> policy update" to the learner (reward shaping, GAE, and the gradient steps all live
there). PPO's `PPOLearner` and curiosity's `ICMLearner` are two such learners — the strategy
treats them identically through the `OnPolicyLearner` protocol, so a new on-policy method is a
new learner, never a new knob here.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, Protocol

import numpy as np

from rl_factory.data_classes import TrainerConfig
from rl_factory.vector_env import VectorEnv
from rl_factory.training.rollout import RolloutBuffer
from rl_factory.training.episode_tracker import EpisodeTracker
from rl_factory.training.strategy import TrainStrategy

if TYPE_CHECKING:
    import torch

    from rl_factory.data_classes import Agent, Environment, Metrics
    from rl_factory.data_classes.weights import StateDict

logger = logging.getLogger(__name__)


class OnPolicyConfig(Protocol):
    """The one collection knob the strategy reads off a learner's config: the rollout length (T)
    to collect before handing the segment back. Structural, so `PPOConfig` (and any config that
    reuses it, e.g. ICM's) satisfies it without the strategy importing a model-specific type."""

    rollout_length: int


class OnPolicyLearner(Protocol):
    """What `OnPolicyStrategy` needs of a learner: the rollout length to collect, a `learn` that
    turns a raw rollout (+ bootstrap values) into one update, and `weights` to checkpoint.

    A structural contract — `PPOLearner` and `ICMLearner` both satisfy it — so the strategy stays
    agnostic to *which* on-policy method it drives."""

    @property
    def config(self) -> OnPolicyConfig: ...

    def learn(self, rollout: RolloutBuffer, last_values: np.ndarray) -> Metrics: ...

    def weights(self) -> StateDict: ...


EnvBuilder = Callable[[], "Environment"]
AgentBuilder = Callable[["Environment", float, "torch.device"], "Agent"]
LearnerBuilder = Callable[["Agent", "torch.device"], OnPolicyLearner]


class OnPolicyStrategy(TrainStrategy):
    """Vectorized-env collection driving an on-policy learner (PPO / curiosity-driven PPO)."""

    def __init__(
        self,
        build_env: EnvBuilder,
        build_agent: AgentBuilder,
        build_learner: LearnerBuilder,
        config: TrainerConfig = TrainerConfig(),
    ) -> None:
        super().__init__(config)
        self._build_env = build_env
        self._build_agent = build_agent
        self._build_learner = build_learner
        self._vec_env: VectorEnv | None = None
        self._agent: Agent | None = None
        self._learner: OnPolicyLearner | None = None
        self._states: np.ndarray | None = None
        self._tracker: EpisodeTracker | None = None

    def setup(self) -> None:
        env = self._build_env()                       # one throwaway env to size the net
        self._agent = self._build_agent(env, 0.0, self._device)   # owns the (shared) net; acts
        self._learner = self._build_learner(self._agent, self._device)   # learns over that net
        env.close()
        n_envs = self._config.n_actors
        logger.info("on-policy: %d vec-env(s); %s on %s; rollout=%d",
                    n_envs, type(self._learner).__name__, self._device, self._learner.config.rollout_length)
        self._vec_env = VectorEnv(build_env=self._build_env, n_envs=n_envs, base_seed=self._config.base_seed)
        self._states = self._vec_env.reset()
        self._tracker = EpisodeTracker(n_envs=n_envs)

    def step(self) -> tuple[int, dict[str, float]]:
        config = self._learner.config
        buffer = RolloutBuffer()

        for _ in range(config.rollout_length):
            actions, log_probs, values = self._agent.act(self._states)
            next_states, rewards, dones, infos = self._vec_env.step(actions)
            # Store the raw transition (incl. next_states, which a curiosity learner needs); the
            # learner owns reward scaling / intrinsic bonus / GAE, so the strategy adds nothing.
            buffer.add(
                states=self._states, actions=actions, log_probs=log_probs,
                values=values, rewards=rewards, dones=dones, next_states=next_states,
            )
            self._tracker.update(rewards=rewards, dones=dones, infos=infos)
            self._states = next_states

        last_values = self._agent.bootstrap_values(self._states)
        metrics = self._learner.learn(rollout=buffer, last_values=last_values).as_dict()
        self._tracker.flush_into(metrics)
        return config.rollout_length * self._vec_env.num_envs, metrics

    def weights(self) -> StateDict:
        return self._learner.weights()

    def teardown(self) -> None:
        if self._vec_env is not None:
            self._vec_env.close()
