"""The `Transition` type — one stored environment step."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray


class Transition(NamedTuple):
    """One stored step. States kept as uint8 (4, 84, 84) to save memory."""
    state: NDArray[np.uint8]
    action: int
    reward: float
    next_state: NDArray[np.uint8]
    done: bool
