"""Flux of recorded rows, from their own calibration or a caller's."""

from math import isfinite

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from zcu_tools.analysis.flux import (
    DevicePeriod,
    FluxFrame,
    flux_from_device_values,
)


def flux_from_frame(
    table: pd.DataFrame,
    *,
    fallback_frame: FluxFrame | None = None,
) -> NDArray[np.float64]:
    """Return each record's normalized flux in Phi0, preserving row order.

    Each row, nested or dotted, uses the first evidence it has: a finite flux
    column, then flux_frame.offset plus devices.<name>.value /
    flux_frame.period.<name>, then fallback_frame. A row without a frame, or
    whose offset is null, was recorded before calibration; without a
    fallback_frame it becomes NaN.
    Missing device values contribute zero. Dotted membership uses non-null
    period cells, because flattening loses the distinction between a missing
    key and an explicit NaN; only nested input rejects an explicit NaN.
    Row frames use native calibration units without checking unit labels.
    Fallback checks value_unit against DevicePeriod.unit for each present value.
    Malformed frames and present inf, boolean, text or other invalid values
    raise ValueError naming the row and the used field, and never fall back.
    No unit conversion or file reads occur, and the input is unchanged. An
    empty table returns an empty float array.
    """
    values = np.full(len(table), np.nan, dtype=np.float64)
    for position, (index, row) in enumerate(table.iterrows()):
        try:
            if not _absent(row.get("flux")):
                values[position] = _record_number(row["flux"], "flux")
                continue
            frame = _row_flux_frame(row)
            if frame is not None:
                values[position] = _flux_for_record(row, frame, check_units=False)
            elif fallback_frame is not None:
                values[position] = _flux_for_record(
                    row, fallback_frame, check_units=True
                )
        except ValueError as exc:
            raise ValueError(f"row {index!r}: {exc}") from exc
    return values


def _absent(value: object) -> bool:
    return (
        value is None
        or value is pd.NA
        or (isinstance(value, (float, np.floating)) and bool(np.isnan(value)))
    )


def _row_flux_frame(row: pd.Series) -> FluxFrame | None:
    """Read the row's own calibration, or None when it was not calibrated."""
    raw: object = row.get("flux_frame")
    if isinstance(raw, dict):
        if not {"offset", "period"} <= raw.keys():
            raise ValueError("flux_frame must contain offset and period")
        offset: object = raw["offset"]
        periods: object = raw["period"]
        uncalibrated = offset is None
    else:
        if not _absent(raw):
            raise ValueError("flux_frame must contain offset and period")
        offset = row.get("flux_frame.offset")
        periods = {
            column.removeprefix("flux_frame.period."): value
            for column, value in row.items()
            if isinstance(column, str)
            and column.startswith("flux_frame.period.")
            and not _absent(value)
        }
        uncalibrated = _absent(offset)
    if not isinstance(periods, dict):
        raise ValueError("flux_frame.period must be a device mapping")
    devices = {name: _device_frame(name, period) for name, period in periods.items()}
    if uncalibrated:
        return None
    return FluxFrame(_record_number(offset, "flux_frame.offset"), devices)


def _device_frame(name: str, period: object) -> DevicePeriod:
    field = f"flux_frame.period.{name}"
    period_value = _record_number(period, field)
    try:
        return DevicePeriod(period_value)
    except ValueError as exc:
        raise ValueError(f"{field}: {exc}") from exc


def _record_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{field} must be a real number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{field} must be finite") from exc
    if not isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


def _flux_for_record(row: pd.Series, frame: FluxFrame, *, check_units: bool) -> float:
    values: dict[str, float] = {}
    for name, device in frame.devices.items():
        devices: object = row.get("devices")
        if isinstance(devices, dict):
            entry: object = devices.get(name)
            if entry is None:
                continue
            if not isinstance(entry, dict):
                raise ValueError(f"devices.{name} must be a value mapping")
            if "value" not in entry:
                continue
            value: object = entry["value"]
            unit: object = entry.get("value_unit")
        else:
            if not _absent(devices):
                raise ValueError("devices must be a device mapping")
            column = f"devices.{name}.value"
            if column not in row:
                continue
            value = row[column]
            if _absent(value):
                continue
            unit = row.get(f"devices.{name}.value_unit")
        values[name] = _record_number(value, f"devices.{name}.value")
        if check_units and unit != device.unit:
            raise ValueError(
                f"devices.{name}.value_unit must match fallback unit {device.unit!r}"
            )
    return flux_from_device_values(frame, values)
