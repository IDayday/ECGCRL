"""Small environment compatibility helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BoxSpace:
    shape: tuple[int, ...]
    low: float
    high: float

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(self.low, self.high, size=self.shape).astype(np.float32)
