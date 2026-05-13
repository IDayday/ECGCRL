"""Safe non-recursive closure utilities.

The first implementation keeps closure deliberately conservative. It samples two
same-trajectory segments from replay and derives a one-sided lower-bound target
from observed gaps. It does not bootstrap from the critic's own predictions and
it does not feed closure labels directly into the actor.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from .config import AlgorithmConfig


def closure_targets_from_gaps(batch: Dict[str, np.ndarray], algo: AlgorithmConfig) -> np.ndarray:
    """Return gamma^(gap1+gap2), clipped by the configured minimum target."""
    total = np.asarray(batch["total_gaps"], dtype=np.float32)
    return np.maximum(np.power(algo.gamma, total), algo.closure_min_target).astype(np.float32)
