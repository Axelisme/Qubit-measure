"""Count-array records for two-line duration scans."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

import numpy as np
from numpy.typing import NDArray
from zcu_tools.experiment import BaseResult, DataMeta

from ._readout import PairStats


@dataclass(frozen=True)
class RabiScanResult(BaseResult):
    """Coordinates, played durations in us and unchanged float64 class counts.

    coordinates are relative phase degrees or common MHz frequency, as named by
    the leaf Result. stats has axes (coordinate, duration, Qubit1 class,
    Qubit2 class) after any herald selection. Unmeasured points
    remain NaN; completed rounds survive
    cancellation. There is no shot axis or IQ. The RunContext stop signal carries
    only a stop request and reason. Execution errors propagate from run as
    exceptions; a normal return after a stop request may contain partial counts.
    """

    coordinates: NDArray[np.float64]
    durations: Annotated[NDArray[np.float64], DataMeta("Drive duration", unit="us")]
    stats: Annotated[
        PairStats,
        DataMeta(
            "Class counts",
            dims=(
                "Drive coordinate",
                "Drive duration",
                "Terminal Qubit1",
                "Terminal Qubit2",
            ),
            unit="count",
        ),
    ]
