"""Use the same hardware wait sweep for thermal and driven readout-chain T1."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from qick import QickConfig
from zcu_tools.experiment.v2.utils.round_zcu import sweep2array
from zcu_tools.experiment.v2.utils.t1_sampling import materialize_nonuniform_t1_delays
from zcu_tools.program.v2 import SweepCfg, TimelineBuilder

T1Sampling = Literal["linear", "decay"]


@dataclass(frozen=True)
class T1WaitSweep:
    """A wait sweep registered on one timeline builder."""

    delays_us: NDArray[np.float64]
    """One tProc-quantized delay per point in acquisition order, in µs."""
    append_wait: Callable[[], None]
    """Append the swept wait at the current reference of that builder."""


def add_t1_wait_sweep(
    builder: TimelineBuilder,
    delay: SweepCfg,
    *,
    sampling: T1Sampling,
    soccfg: QickConfig,
) -> T1WaitSweep:
    """Register a loop named delay and return its saved coordinates and wait operation.

    Use the builder's board configuration for soccfg. The delay range is in µs.
    Linear uses a native sweep; decay concentrates points early and uses a
    lookup table. Sweep errors propagate, including decay points that collapse
    to the same cycle. Register before building, then call append_wait once per
    segment after any drive has advanced the reference to the start of the wait.
    """
    if sampling == "linear":
        delays_us = sweep2array(delay, "time", {"soccfg": soccfg})
        parameter = builder.add_sweep("delay", delay)
    else:
        table = materialize_nonuniform_t1_delays(delay, soccfg=soccfg)
        delays_us = table.times_us
        parameter = builder.add_table_sweep("delay", delays_us.tolist())

    def append_wait() -> None:
        builder.delay(parameter)

    return T1WaitSweep(delays_us, append_wait)
