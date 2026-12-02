"""Frequency variant of the ZigZagScan experiment."""

from typing import Annotated, ClassVar, Literal

from zcu_tools.cfg_model import FieldMeta
from zcu_tools.experiment import AxesSpec
from zcu_tools.program.v2 import SweepCfg

from .core import (
    ZigZagScanBase,
    ZigZagScanCommonCfg,
    ZigZagScanResult,
    zigzag_scan_axes,
)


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


class ZigZagScanFreqExp(ZigZagScanBase[ZigZagScanFreqCfg]):
    """Measure repeated-gate error versus repeated-gate frequency."""

    _scan_field: ClassVar[Literal["gain", "freq"]] = "freq"
    _scan_label: ClassVar[str] = "Repeated gate RF frequency (MHz)"
    _scan_unit: ClassVar[str] = "MHz"

    AXES_SPEC: ClassVar[AxesSpec[ZigZagScanResult, ZigZagScanFreqCfg]] = (
        zigzag_scan_axes(
            ZigZagScanFreqCfg,
            tag="twotone/zigzag_scan/freq",
            sweep_axis=AxesSpec.Axis(
                "values", label="Sweep value", unit="Hz", scale=1e6
            ),
        )
    )

    def _sweep(self, cfg: ZigZagScanFreqCfg) -> SweepCfg:
        return cfg.freq
