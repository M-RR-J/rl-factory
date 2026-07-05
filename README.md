# rl-factory

A lean, **environment-agnostic** reinforcement-learning training engine. A single `Trainer` drives
a pluggable `TrainStrategy`; models register themselves and are assembled by name. The design goal
is simple: **adding a new RL algorithm is registering a learner, not rewriting a training loop.**

rl-factory knows nothing about any specific algorithm or environment — those are supplied by a
consumer (see [rl-ablations](../rl-ablations), which reproduces DQN, PPO, ICM, RND, and kNN novelty
on Super Mario Bros on top of this engine).

## The shape

- **`Trainer`** — owns only the shared concerns: the env-step budget, checkpointing, and logging.
- **`TrainStrategy`** — the pluggable *how*: `setup / step / weights / teardown`. Two concrete
  strategies ship: `OnPolicyStrategy` (vectorized rollout) and `OffPolicyStrategy` (replay buffer).
- **The registry** — `register_model(name, build_agent=…, build_learner=…, family=…)`. Whether a
  model is on- or off-policy is **data** (its `family`), so there is no per-algorithm branching.
- **Typed contracts** (`rl_factory.data_classes`) — `Agent`, `Learner`, `Environment`, configs.

## Registering a model

```python
from rl_factory import register_model, StrategyFamily

register_model(
    "dqn",
    build_agent=dqn.build_agent,      # (env, epsilon, device) -> Agent
    build_learner=dqn.build_learner,  # turns experience into a weight update
    family=StrategyFamily.OFF_POLICY,
)
```

Then anywhere:

```python
from rl_factory import algorithm, Trainer

algo = algorithm("dqn")
strategy = algo.make_strategy(build_env, trainer_config)   # you supply the env builder
Trainer(strategy=strategy, config=trainer_config).run()
```

## Install

```bash
pip install -e .
```

Requires Python ≥ 3.12. Depends only on `numpy` and `torch` — no environment, no algorithms.
