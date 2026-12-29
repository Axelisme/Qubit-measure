from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def normalize_signal(x: NDArray[np.float64]) -> NDArray[np.float64]:
    x_min, x_max = np.min(x), np.max(x)
    x_center = (x_max + x_min) / 2
    return 2 * (x - x_center) / (x_max - x_min)
