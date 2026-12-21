"""How the bias-swept figures show the coupler bias; cfg and files keep the source unit."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from zcu_tools.datafile import JsonObject
from zcu_tools.device.snapshot import snapshot_scalar_values
from zcu_tools.experiment.metadata import RunMetadataContent


@dataclass(frozen=True)
class BiasDisplay:
    """The unit in which one figure shows every bias.

    A bias saved in the DC source unit times factor is the number shown, in unit.
    """

    factor: float
    unit: str

    def text(self, bias: float) -> str:
        """Write one saved bias in the shown unit, such as "2.8 mA" for 0.0028 A."""
        return f"{bias * self.factor:.6g} {self.unit}"


def bias_display(
    dc_values: NDArray[np.float64], dc_unit: Literal["native", "V", "A"]
) -> BiasDisplay:
    """Show currents in mA, or in µA if the whole scan stays below 1 mA.

    dc_values are the scanned biases in dc_unit. Volts and native values stay as
    they are saved.
    """
    if dc_unit == "A":
        if np.abs(dc_values).max() >= 1e-3:
            return BiasDisplay(1e3, "mA")
        return BiasDisplay(1e6, "µA")
    return BiasDisplay(1, "device units" if dc_unit == "native" else dc_unit)


def bias_before_run(metadata: JsonObject, dc_device: str) -> float | None:
    """Return where the source was before the Run moved it, in its own unit.

    metadata is RunRecord.metadata, whose device_snapshot is read before the first
    shot. Return None for records made without a snapshot or without dc_device in
    it. A recorded value that is not a finite number raises ValueError.
    """
    snapshot = RunMetadataContent(metadata).device_snapshot or {}
    before = snapshot_scalar_values(snapshot, [dc_device]).get(dc_device)
    return None if before is None else before.value
