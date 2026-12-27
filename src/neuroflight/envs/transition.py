"""Step data shared by offline probes and managed training extensions."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np


@dataclass(frozen=True, slots=True)
class Transition:
    """Detached inputs for a step metric or a custom reward."""

    observation: np.ndarray
    action: np.ndarray
    next_observation: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    info: dict


def finite_score(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} 必须返回有限实数。")
    return float(value)
