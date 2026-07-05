"""rl-factory — a lean, environment-agnostic reinforcement-learning training engine.

A shared `Trainer` drives a pluggable `TrainStrategy` (on-policy or off-policy). rl-factory knows
nothing about specific algorithms or environments: models register themselves with
`register_model(...)` and are assembled by `algorithm(name)`; the environment is always passed in
as a builder. See `rl_factory.registry` for the registration API.
"""
from rl_factory.registry import (
    Algorithm,
    ModelSpec,
    StrategyFamily,
    agent_builder,
    algorithm,
    learner_builder,
    register_model,
    registered_models,
)
from rl_factory.training.trainer import Trainer

# Common contracts re-exported for ergonomics (also importable from rl_factory.data_classes).
from rl_factory.data_classes import (
    Agent,
    Environment,
    Learner,
    TrainerConfig,
)

__all__ = [
    "Agent",
    "Algorithm",
    "Environment",
    "Learner",
    "ModelSpec",
    "StrategyFamily",
    "Trainer",
    "TrainerConfig",
    "agent_builder",
    "algorithm",
    "learner_builder",
    "register_model",
    "registered_models",
]
