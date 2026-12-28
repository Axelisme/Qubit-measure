"""Frequency variant of the ZigZagScan experiment."""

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
class ZigZagScanFreqResult(ZigZagScanResult):
    """Count-by-frequency mean IQ, with frequency in MHz."""

    values: Annotated[NDArray[np.float64], DataMeta("Frequency", unit="MHz")]
    signals: Annotated[
        NDArray[np.complex128],
        DataMeta("Signal", dims=("Times", "Frequency"), unit="a.u."),
    ]


class ZigZagScanFreqCfg(ZigZagScanCommonCfg):
    """Require a repeated-gate frequency sweep in MHz."""

    freq: Annotated[
        SweepCfg,
        FieldMeta(
            label="Repeated gate RF frequency",
            unit="MHz",
            description="Sweep the RF carrier of the repeated gate, not the initial X90.",
        ),
    ]


class ZigZagScanFreqExp(ZigZagScanBase[ZigZagScanFreqResult, ZigZagScanFreqCfg]):
    """Measure repeated-gate error versus repeated-gate frequency."""

    _scan_field: ClassVar[Literal["gain", "freq"]] = "freq"
    _scan_label: ClassVar[str] = "Repeated gate RF frequency (MHz)"
    _scan_unit: ClassVar[str] = "MHz"

    RUN_SPEC: ClassVar[RunSpec[ZigZagScanFreqResult, ZigZagScanFreqCfg]] = RunSpec(
        tag="twotone/zigzag_scan/freq",
        result_type=ZigZagScanFreqResult,
        cfg_type=ZigZagScanFreqCfg,
        cfg_schema_version="4.0",
        labber_builder=partial(labber_scan, sweep_unit="Hz", scale=1e6),
        native_v3=historical_scan_axes(
            ZigZagScanFreqResult,
            ZigZagScanFreqCfg,
            tag="twotone/zigzag_scan/freq",
            sweep_axis=AxesSpec.Axis(
                "values", label="Sweep value", unit="Hz", scale=1e6
            ),
        ),
    )

    def _sweep(self, cfg: ZigZagScanFreqCfg) -> SweepCfg:
        return cfg.freq
