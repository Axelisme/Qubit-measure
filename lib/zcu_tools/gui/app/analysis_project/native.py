"""Caller-selected native spectrum coordinates."""

from dataclasses import dataclass


@dataclass(frozen=True)
class NativeSpectrumSelection:
    """Explicit Container variable, its device-axis name and instrument identity.

    variable names a 2-D complex variable. device_axis names its native bias
    axis. device is the caller-selected instrument, or the explicit
    unnamed_device isolation choice. No cfg-derived identity is substituted.
    """

    variable: str
    device_axis: str
    device: str = "unnamed_device"
