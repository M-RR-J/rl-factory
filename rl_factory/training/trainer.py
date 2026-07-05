"""The Trainer — a general training coordinator over a pluggable `TrainStrategy`.

The Trainer owns only the *shared* concerns: the run loop, the env-step budget (termination),
periodic checkpointing, and stats logging. *How* experience is collected and learned from is
delegated to a strategy, so one Trainer drives both families:

  - `OffPolicyStrategy` (DQN): a vectorized env + replay buffer; `step()` takes one batched
    ε-greedy step across N envs and does a TD slice over the shared Q-network.
  - `OnPolicyStrategy` (PPO): a vectorized env; `step()` collects one rollout and runs the PPO
    update (batched on the GPU).

A strategy exposes: `setup()`, `step() -> (env_steps_done, metrics)`, `weights()` (for
checkpoints), and `teardown()`.
"""
from __future__ import annotations

import logging

from rl_factory.data_classes import LearnerStats, TrainerConfig
from rl_factory.training.checkpoint import Checkpointer
from rl_factory.training.strategy import TrainStrategy

logger = logging.getLogger(__name__)

# Shared log format with spawned worker processes — %(processName)s attributes each line.
LOG_FORMAT = "%(asctime)s %(processName)s %(name)s %(levelname)s %(message)s"
_LOG_EVERY = 10_000   # log throughput / metric means every N env-steps


class Trainer:
    """Runs a strategy to a total env-step budget, checkpointing and logging along the way."""

    def __init__(self, strategy: TrainStrategy, config: TrainerConfig = TrainerConfig()) -> None:
        self._strategy = strategy
        self._config = config

    def run(self) -> None:
        config = self._config
        checkpointer = Checkpointer(directory=config.checkpoint_dir)
        stats = LearnerStats.create()

        logger.info("training to %s env-steps (%s)", config.steps, type(self._strategy).__name__)
        self._strategy.setup()
        steps = 0
        next_log = _LOG_EVERY
        next_checkpoint = config.checkpoint_every
        try:
            while config.steps is None or steps < config.steps:
                done, metrics = self._strategy.step()
                steps += done
                stats.record(metrics=metrics)
                if steps >= next_log:
                    stats.log(step=steps)
                    next_log += _LOG_EVERY
                if steps >= next_checkpoint:
                    checkpointer.save(weights=self._strategy.weights(), step=steps)
                    next_checkpoint += config.checkpoint_every
            checkpointer.save(weights=self._strategy.weights(), step=steps)   # final backup
            logger.info("done — trained %d env-steps", steps)
        finally:
            self._strategy.teardown()
