"""Gain variant of the ZigZagScan experiment."""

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


class ZigZagScanGainExp(ZigZagScanBase[ZigZagScanGainCfg]):
    """Measure repeated-gate error versus repeated-gate gain."""

    _scan_field: ClassVar[Literal["gain", "freq"]] = "gain"
    _scan_label: ClassVar[str] = "Repeated gate gain (a.u.)"
    _scan_unit: ClassVar[str] = "a.u."

    AXES_SPEC: ClassVar[AxesSpec[ZigZagScanResult, ZigZagScanGainCfg]] = (
        zigzag_scan_axes(
            ZigZagScanGainCfg,
            tag="twotone/zigzag_scan/gain",
            sweep_axis=AxesSpec.Axis("values", label="Sweep value", unit="a.u."),
        )
    )

    def _sweep(self, cfg: ZigZagScanGainCfg) -> SweepCfg:
        return cfg.gain
