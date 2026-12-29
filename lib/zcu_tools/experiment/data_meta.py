"""Names, NumPy-ordered dimensions and units of Result arrays."""

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from zcu_tools.datafile import DataArray


def _default_storage(unit: str) -> tuple[str, float]:
    if unit == "MHz":
        return "Hz", 1e6
    if unit == "us":
        return "s", 1e-6
    return unit, 1.0


@dataclass(frozen=True)
class DataMeta:
    """Declare a Result field's primary dataset without repeating its dtype.

    name is its key under /vars. dims lists dimensions in NumPy order;
    Omit dims for Python scalars (no axes) and vectors named by their key.
    For ProductSums, dims omits the IQ feature axes but includes the trailing
    classification dimensions.
    unit is the memory unit. storage_unit defaults to Hz for MHz and s for
    us, otherwise unit. Only those conversions and identity are supported.
    """

    name: str
    dims: tuple[str, ...] | None = None
    unit: str = ""
    storage_unit: str | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        default, _ = _default_storage(self.unit)
        if self.storage_unit not in (None, self.unit, default):
            pair = self.unit, self.storage_unit
            raise ValueError(f"/vars/{self.name}: unsupported unit conversion {pair!r}")


def logical_dims(meta: DataMeta) -> tuple[str, ...]:
    """Resolve an omitted dimension on an array or ProductSums to its key."""
    return (meta.name,) if meta.dims is None else meta.dims


def storage_unit(meta: DataMeta) -> str:
    """Resolve omission using the whitelist defaults."""
    if meta.storage_unit is not None:
        return meta.storage_unit
    unit, _ = _default_storage(meta.unit)
    return unit


def storage_scale(meta: DataMeta) -> float:
    """Return the factor that converts this field's working values to storage."""
    if meta.storage_unit == meta.unit:
        return 1.0
    _, scale = _default_storage(meta.unit)
    return scale


def to_storage(values: NDArray[np.generic], meta: DataMeta) -> NDArray[np.generic]:
    """Convert to storage units, raising ValueError on overflow or underflow."""
    return _scale(values, storage_scale(meta))


def from_storage(values: NDArray[np.generic], meta: DataMeta) -> NDArray[np.generic]:
    """Convert to working units, raising ValueError on overflow or underflow."""
    return _scale(values, 1.0 / storage_scale(meta))


def _scale(values: NDArray[np.generic], factor: float) -> NDArray[np.generic]:
    if factor == 1.0:
        return values
    if values.dtype.kind in "fc":
        # The factor itself can exceed float16 even when the product fits.
        scaled_values = np.empty_like(values)
        try:
            with np.errstate(over="raise", under="raise"):
                np.multiply(values.real, np.float64(factor), out=scaled_values.real)
                if values.dtype.kind == "c":
                    np.multiply(values.imag, np.float64(factor), out=scaled_values.imag)
        except FloatingPointError as error:
            raise ValueError(
                f"unit conversion is not representable in {values.dtype}"
            ) from error
        return scaled_values
    if values.dtype.kind in "iu":
        # The whitelist contains only multiplication or division by a million.
        numerator, denominator = (
            (int(factor), 1) if factor > 1 else (1, round(1 / factor))
        )
        bounds = np.iinfo(values.dtype.str)
        scaled: list[int] = []
        for value in values.flat:
            integer, remainder = divmod(int(value) * numerator, denominator)
            if remainder or not bounds.min <= integer <= bounds.max:
                raise ValueError(
                    f"unit conversion is not representable in {values.dtype}"
                )
            scaled.append(integer)
        return np.asarray(scaled, dtype=values.dtype).reshape(values.shape)
    raise ValueError(f"unit conversion is not supported for {values.dtype}")


def read_array(
    data: Mapping[str, DataArray],
    name: str,
    *,
    dims: tuple[str, ...],
    unit: str,
    dtype: np.dtype[np.generic],
) -> NDArray[np.generic]:
    """Require a named array with the declared dimensions, unit and dtype."""
    if name not in data:
        raise ValueError(f"/vars/{name}: missing required array")
    array = data[name]
    actual_dims = (name,) if array.dims is None else array.dims
    if actual_dims != dims or array.values.ndim != len(dims):
        raise ValueError(
            f"/vars/{name}: expected dims {dims!r}, got {actual_dims!r} with shape {array.values.shape}"
        )
    if array.unit != unit:
        raise ValueError(f"/vars/{name}: expected unit {unit!r}, got {array.unit!r}")
    actual_dtype = array.values.dtype
    # UTF-8 strings do not have a fixed NumPy width on disk.
    matches_dtype = (
        actual_dtype.kind == "U" if dtype.kind == "U" else actual_dtype == dtype
    )
    if not matches_dtype:
        raise ValueError(f"/vars/{name}: expected dtype {dtype}, got {actual_dtype}")
    return array.values
