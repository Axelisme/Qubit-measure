"""Frequency variant of the ZigZagScan experiment."""

from typing import ClassVar

from zcu_tools.experiment import AxesSpec

from .core import ZigZagScanBase, ZigZagScanResult, zigzag_scan_axes
from .core import ZigZagScanCfg as _SharedCfg


# The class name is persisted in docs/cfg; the tag distinguishes the variants.
class ZigZagScanCfg(_SharedCfg):
    """Require a repeated-gate frequency sweep and leave gain unset."""

    _sweep = "freq"


class ZigZagScanFreqExp(ZigZagScanBase[ZigZagScanCfg]):
    """Measure repeated-gate error versus repeated-gate frequency."""

    AXES_SPEC: ClassVar[AxesSpec[ZigZagScanResult, ZigZagScanCfg]] = zigzag_scan_axes(
        ZigZagScanCfg, tag="twotone/zigzag_scan/freq"
    )
