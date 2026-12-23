"""Environment-owned physical time, independent of acquisition pacing speed."""

import math
from dataclasses import dataclass

from zcu_tools.utils.clock import ExperimentClock


@dataclass(frozen=True)
class SimulationTiming:
    """Pacing policy and physical clock, fixed when a binding is constructed.

    time_scale: finite nonnegative multiplier of the physical round duration
        used only for pacing sleep, default zero. One paces at physical speed.
    clock: environment-owned shared clock, or None to skip physical accounting.
        Its offset always uses unscaled duration, even when time_scale is zero.
        Binding never closes or resets it. No hardware acquisition uses it.
    """

    time_scale: float = 0.0
    clock: ExperimentClock | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.time_scale) or self.time_scale < 0:
            raise ValueError("time_scale must be finite and nonnegative")
