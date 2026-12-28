"""Gain variant of the ZigZagScan experiment."""

from dataclasses import dataclass
from functools import partial
from typing import Annotated, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray
from zcu_tools.cfg_model import FieldMeta
from zcu_tools.experiment import AxesSpec, DataMeta, RunSpec
from zcu_tools.program.v2 import SweepCfg

from .core import (
    ZigZagScanBase,
    ZigZagScanCommonCfg,
    ZigZagScanResult,
    historical_scan_axes,
    labber_scan,
)


@dataclass(frozen=True)
class ZigZagScanGainResult(ZigZagScanResult):
    """Count-by-gain mean IQ, with gain in a.u.."""

    values: Annotated[NDArray[np.float64], DataMeta("Gain", unit="a.u.")]
    signals: Annotated[
        NDArray[np.complex128],
        DataMeta("Signal", dims=("Times", "Gain"), unit="a.u."),
    ]


class ZigZagScanGainCfg(ZigZagScanCommonCfg):
    """Require a repeated-gate gain sweep in a.u.."""

    gain: Annotated[
        SweepCfg,
        FieldMeta(
            label="Repeated gate gain",
            unit="a.u.",
            description="Sweep the signed gain of the repeated gate, not the initial X90.",
        ),
    ]


class ZigZagScanGainExp(ZigZagScanBase[ZigZagScanGainResult, ZigZagScanGainCfg]):
    """Measure repeated-gate error versus repeated-gate gain."""

    _scan_field: ClassVar[Literal["gain", "freq"]] = "gain"
    _scan_label: ClassVar[str] = "Repeated gate gain (a.u.)"
    _scan_unit: ClassVar[str] = "a.u."

    RUN_SPEC: ClassVar[RunSpec[ZigZagScanGainResult, ZigZagScanGainCfg]] = RunSpec(
        tag="twotone/zigzag_scan/gain",
        result_type=ZigZagScanGainResult,
        cfg_type=ZigZagScanGainCfg,
        cfg_schema_version="4.0",
        labber_builder=partial(labber_scan, sweep_unit="a.u.", scale=1.0),
        native_v3=historical_scan_axes(
            ZigZagScanGainResult,
            ZigZagScanGainCfg,
            tag="twotone/zigzag_scan/gain",
            sweep_axis=AxesSpec.Axis("values", label="Sweep value", unit="a.u."),
        ),
    )

    def _sweep(self, cfg: ZigZagScanGainCfg) -> SweepCfg:
        return cfg.gain
