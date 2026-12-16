from __future__ import annotations

from typing import TypeAlias

from .base import (
    BaseDevice,
    BaseDeviceInfo,
    DeviceActivity,
    DeviceBusyError,
    DeviceMapping,
)
from .fake import FakeDevice, FakeDeviceInfo
from .manager import (
    DeviceCloseFailure,
    DeviceCloseInProgressError,
    DeviceManager,
)
from .mg3692 import AnritsuMG3692, AnritsuMG3692Info
from .sgs100a import RohdeSchwarzSGS100A, RohdeSchwarzSGS100AInfo
from .snapshot import (
    DeviceScalar,
    snapshot_numeric_names,
    snapshot_numeric_values,
    snapshot_scalar_values,
)
from .yoko import YOKOGS200, YOKOGS200Info

DeviceInfo: TypeAlias = (
    YOKOGS200Info | RohdeSchwarzSGS100AInfo | FakeDeviceInfo | AnritsuMG3692Info
)


__all__ = [
    # base
    "BaseDevice",
    "BaseDeviceInfo",
    "DeviceActivity",
    "DeviceMapping",
    "DeviceBusyError",
    # manager
    "DeviceManager",
    "DeviceCloseFailure",
    "DeviceCloseInProgressError",
    # devices
    "YOKOGS200",
    "YOKOGS200Info",
    "RohdeSchwarzSGS100A",
    "RohdeSchwarzSGS100AInfo",
    "FakeDevice",
    "FakeDeviceInfo",
    "AnritsuMG3692",
    "AnritsuMG3692Info",
    # historical scalar values
    "DeviceScalar",
    "snapshot_numeric_names",
    "snapshot_numeric_values",
    "snapshot_scalar_values",
    # other
    "DeviceInfo",
]
