"""The model registry — the open-registration heart of rl-factory.

rl-factory knows *nothing* about specific algorithms. A model package (typically in a separate
repo) calls `register_model(...)` at import time; from then on `algorithm(name)` can assemble it
into everything the `Trainer` needs. Whether a model is on- or off-policy is **data** (its
`family`), so there is no per-algorithm branching anywhere in the engine — adding a model is a
registration, not a new code path.

    from rl_factory import register_model, StrategyFamily
    from my_models.dqn import factory as dqn

    register_model(
        "dqn",
        build_agent=dqn.build_agent,
        build_learner=dqn.build_learner,
        family=StrategyFamily.OFF_POLICY,
    )
"""
from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Callable, NamedTuple

if TYPE_CHECKING:
    from rl_factory.data_classes import Agent, Environment, Learner, TrainerConfig
    from rl_factory.training.strategy import TrainStrategy

# build_agent(env, epsilon, device) -> Agent. build_learner's signature differs by family
# (off-policy: (env, buffer, device); on-policy: (agent, device)), so it's kept loose here —
# each strategy calls its own learner builder with the right arguments.
AgentBuilder = Callable[..., "Agent"]
LearnerBuilder = Callable[..., "Learner"]
EnvBuilder = Callable[[], "Environment"]
StrategyBuilder = Callable[[EnvBuilder, "TrainerConfig"], "TrainStrategy"]


class StrategyFamily(StrEnum):
    """Which training loop a model uses — the one real axis of variation."""

    OFF_POLICY = "off_policy"   # async actors + replay buffer (e.g. DQN, a random baseline)
    ON_POLICY = "on_policy"     # vectorized env + on-policy rollout (e.g. PPO and curiosity-driven PPO)


class ModelSpec(NamedTuple):
    """Everything the registry stores for one model."""

    build_agent: AgentBuilder
    build_learner: LearnerBuilder | None   # None for models that don't learn (e.g. random)
    family: StrategyFamily


class Algorithm(NamedTuple):
    """Everything needed to train + evaluate one model: its acting policy (for evaluation /
    off-policy actors) and how to build the `TrainStrategy` that drives it. The env builder is
    passed into `make_strategy`, so this stays environment-agnostic."""

    build_agent: AgentBuilder
    make_strategy: StrategyBuilder


_REGISTRY: dict[str, ModelSpec] = {}


def register_model(
    name: str,
    *,
    build_agent: AgentBuilder,
    build_learner: LearnerBuilder | None,
    family: StrategyFamily,
) -> None:
    """Register a model under `name` (the value used by a config's `agent:` field). Call once per
    model, at import time. Raises if `name` is already taken."""
    if name in _REGISTRY:
        raise ValueError(f"model {name!r} is already registered")
    _REGISTRY[name] = ModelSpec(build_agent=build_agent, build_learner=build_learner, family=family)


def registered_models() -> list[str]:
    """The names registered so far (sorted)."""
    return sorted(_REGISTRY)


def agent_builder(name: str) -> AgentBuilder:
    """The `build_agent(env, epsilon, device)` for the registered model."""
    return _spec(name).build_agent


def learner_builder(name: str) -> LearnerBuilder | None:
    """The `build_learner` for the registered model, or None if it doesn't learn."""
    return _spec(name).build_learner


def algorithm(name: str) -> Algorithm:
    """The `Algorithm` bundle for the registered model — its acting policy + strategy wiring."""
    spec = _spec(name)

    def make_strategy(build_env: EnvBuilder, config: TrainerConfig) -> TrainStrategy:
        return _build_strategy(spec.family, build_env, spec.build_agent, spec.build_learner, config)

    return Algorithm(build_agent=spec.build_agent, make_strategy=make_strategy)


def _spec(name: str) -> ModelSpec:
    try:
        return _REGISTRY[name]
    except KeyError:
        known = registered_models() or ["(none registered — did you import your models package?)"]
        raise ValueError(f"unknown model {name!r}; registered: {known}") from None


def _build_strategy(
    family: StrategyFamily,
    build_env: EnvBuilder,
    build_agent: AgentBuilder,
    build_learner: LearnerBuilder | None,
    config: TrainerConfig,
) -> TrainStrategy:
    """Construct the strategy for a family. Both take the same builders + config; each strategy
    owns its family-specific pieces (the replay buffer / the shared net) internally. A new
    on-policy method rides `OnPolicyStrategy` unchanged — it's just a different `build_learner`."""
    if family is StrategyFamily.ON_POLICY:
        from rl_factory.training.on_policy import OnPolicyStrategy

        return OnPolicyStrategy(
            build_env=build_env, build_agent=build_agent, build_learner=build_learner, config=config,
        )
    from rl_factory.training.off_policy import OffPolicyStrategy

    return OffPolicyStrategy(
        build_env=build_env, build_agent=build_agent, build_learner=build_learner, config=config,
    )
