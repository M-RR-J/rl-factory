"""Data classes and non-algorithmic base infrastructure.

Everything here is either a value type (NamedTuple / enum) or a generic, non-algorithmic
base class (the Agent/Learner interfaces, the replay buffer). Algorithm-specific code lives
in `models/`. Import from the package: `from rl_factory.data_classes import Transition, Agent, ReplayBuffer`.
"""
# Value types (NamedTuples / enums)
from rl_factory.data_classes.agent_config import AgentConfig
from rl_factory.data_classes.batch import Batch
from rl_factory.data_classes.episode_result import EpisodeResult
from rl_factory.data_classes.learner_stats import LearnerStats
from rl_factory.data_classes.metrics import Metrics
from rl_factory.data_classes.preprocess_config import PreprocessConfig
from rl_factory.data_classes.progress import Progress
from rl_factory.data_classes.run_summary import RunSummary
from rl_factory.data_classes.step_result import StepResult
from rl_factory.data_classes.trainer_config import TrainerConfig
from rl_factory.data_classes.transition import Transition
from rl_factory.data_classes.wrapper import Wrapper

# Base / non-algorithmic infrastructure
from rl_factory.data_classes.agent import Agent
from rl_factory.data_classes.environment import Environment
from rl_factory.data_classes.prediction import Prediction
from rl_factory.data_classes.state import Action, State
from rl_factory.data_classes.buffer import ReplayBuffer
from rl_factory.data_classes.learner import Learner

__all__ = [
    "Action",
    "Agent",
    "AgentConfig",
    "Batch",
    "Environment",
    "EpisodeResult",
    "Learner",
    "LearnerStats",
    "Metrics",
    "Prediction",
    "PreprocessConfig",
    "Progress",
    "ReplayBuffer",
    "RunSummary",
    "State",
    "StepResult",
    "TrainerConfig",
    "Transition",
    "Wrapper",
]
