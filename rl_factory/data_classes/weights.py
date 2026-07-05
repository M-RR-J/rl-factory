"""The `StateDict` type — a PyTorch model's weights, as exchanged between learner and agent.

This is the concrete shape of the `Any` weights the base `Agent`/`Learner` declare: a
PyTorch `state_dict` mapping parameter names to tensors. A learner publishes one, an
actor's agent loads it, and the checkpointer saves it. (Kept on CPU when it crosses a
process or disk boundary — see `DQNLearner.weights`.)
"""
import torch

StateDict = dict[str, torch.Tensor]
