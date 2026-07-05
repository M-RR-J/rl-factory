"""The environment's I/O primitives: `State` (an observation) and `Action`.

These are the lowest-level value aliases the rest of the package builds on — `StepResult`,
`Environment`, and every agent are phrased in terms of them, so they live on their own to keep
those modules free of import cycles.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

# A state is an observation from the environment: an array of pixels.
# Raw frames are (240, 256, 3); after preprocessing wrappers, (4, 84, 84).
State = NDArray[np.uint8]

# A single action is an index into a discrete action space (0..6 for SIMPLE_MOVEMENT).
Action = int
