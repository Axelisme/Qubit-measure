"""Pure projection of historical device Info snapshots to scalar values."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class DeviceScalar:
    """A device's finite native value and nonempty unit, without conversion."""

    value: float
    unit: str


def snapshot_scalar_values(
    snapshot: Mapping[str, Mapping[str, object]], names: Iterable[str]
) -> dict[str, DeviceScalar]:
    """Read requested historical Info value/value_unit fields without I/O.

    Missing names are omitted, not replaced by zero. Present names must contain
    a finite int/float value (not bool); otherwise ValueError names the device.
    Missing value_unit means native. Invalid/empty units also raise ValueError.
    Returned values are detached and no input or current driver is changed.
    """
    result: dict[str, DeviceScalar] = {}
    for name in names:
        if name not in snapshot:
            continue
        info = snapshot[name]
        value = _finite_value(info.get("value"))
        if value is None:
            raise ValueError(f"Device {name!r} needs a finite numeric scalar value")
        result[name] = DeviceScalar(float(value), _value_unit(name, info))
    return result


# ADR-0072: whole-snapshot reads skip nonnumeric values; named reads reject them.
def snapshot_numeric_values(
    snapshot: Mapping[str, Mapping[str, object]],
) -> dict[str, DeviceScalar]:
    """Read every device with a finite int/float value (not bool), in snapshot order.

    Missing, nonnumeric and nonfinite values are skipped. Missing value_unit
    means native; a finite numeric value with an empty or non-text unit raises
    ValueError naming the device. No I/O; inputs are not changed.
    """
    result: dict[str, DeviceScalar] = {}
    for name, info in snapshot.items():
        value = _finite_value(info.get("value"))
        if value is not None:
            result[name] = DeviceScalar(value, _value_unit(name, info))
    return result


def snapshot_numeric_names(
    snapshot: Mapping[str, Mapping[str, object]],
) -> tuple[str, ...]:
    """List names with a finite int/float Info value (not bool), in snapshot order.

    Missing, nonnumeric and nonfinite values are skipped. Units are not read,
    so an invalid unit cannot prevent listing the name. No I/O or mutation.
    """
    return tuple(
        name
        for name, info in snapshot.items()
        if _finite_value(info.get("value")) is not None
    )


def _finite_value(value: object) -> int | float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) or (isinstance(value, float) and math.isfinite(value)):
        return value
    return None


def _value_unit(name: str, info: Mapping[str, object]) -> str:
    unit = info.get("value_unit", "native")
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError(f"Device {name!r} has an invalid value_unit")
    return unit
