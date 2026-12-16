"""Caller-selected native spectrum coordinates."""

from dataclasses import dataclass


@dataclass(frozen=True)
class NativeSpectrumSelection:
    """Explicit native coordinates: a 2-D complex variable and its bias axis.

    variable names the Container variable. device_axis names the variable's
    native device axis. The instrument name is supplied separately.
    """

    variable: str
    device_axis: str
