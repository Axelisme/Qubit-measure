"""Names, NumPy-ordered dimensions and units of Result arrays."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from zcu_tools.datafile import DataArray
from zcu_tools.datafile.data_array import validate_dims


def _default_storage(unit: str) -> tuple[str, float]:
    if unit == "MHz":
        return "Hz", 1e6
    if unit == "us":
        return "s", 1e-6
    return unit, 1.0


@dataclass(frozen=True)
class Dim:
    """A logical axis with a fixed size or ordered index labels, not both.

    name identifies the shared dimension. size is its positive length, inferred
    from labels when supplied. Invalid declarations raise ValueError.
    """

    name: str
    size: int
    labels: tuple[str, ...] | None

    def __init__(
        self,
        name: str,
        *,
        size: int | None = None,
        labels: tuple[str, ...] | None = None,
    ) -> None:
        if type(name) is not str or not name or "\0" in name:
            raise ValueError("expected a nonempty dimension name without NUL")
        if labels is not None:
            if size is not None:
                raise ValueError(
                    f"dimension {name!r}: specify size or labels, not both"
                )
            if type(labels) is not tuple or any(
                type(label) is not str or "\0" in label for label in labels
            ):
                raise ValueError(f"dimension {name!r}: expected a tuple of text labels")
            size = len(labels)
        if type(size) is not int or size < 1:
            raise ValueError(f"dimension {name!r}: expected a positive size or labels")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "size", size)
        object.__setattr__(self, "labels", labels)


@dataclass(frozen=True)
class DataMeta:
    """Declare a Result field's primary dataset without repeating its dtype.

    name is its key under /vars. dims lists names or Dim objects in NumPy order.
    Omit dims for Python scalars (no axes) and vectors named by their key.
    For ProductSums, dims omits the IQ feature axes but includes the trailing
    classification dimensions.
    unit is the memory unit. storage_unit defaults to Hz for MHz and s for
    us, otherwise unit. Only those conversions and identity are supported.
    """

    name: str
    dims: tuple[str | Dim, ...] | None = None
    unit: str = ""
    storage_unit: str | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        default, _ = _default_storage(self.unit)
        if self.storage_unit not in (None, self.unit, default):
            pair = self.unit, self.storage_unit
            raise ValueError(f"/vars/{self.name}: unsupported unit conversion {pair!r}")


def logical_dims(meta: DataMeta) -> tuple[str, ...]:
    """Resolve an omitted dimension on an array or ProductSums to its key."""
    if meta.dims is None:
        return (meta.name,)
    return tuple(dim.name if isinstance(dim, Dim) else dim for dim in meta.dims)


def fixed_dimensions(fields: Iterable[DataMeta]) -> dict[str, Dim]:
    """Combine compatible size and label declarations or raise ValueError."""
    fixed: dict[str, Dim] = {}
    for meta in fields:
        for dim in meta.dims or ():
            if not isinstance(dim, Dim):
                continue
            previous = fixed.get(dim.name)
            if previous is not None:
                if previous.size != dim.size:
                    raise ValueError(f"dimension {dim.name!r}: conflicting sizes")
                if dim.labels is None:
                    continue
                if previous.labels is not None and previous.labels != dim.labels:
                    raise ValueError(f"dimension {dim.name!r}: conflicting labels")
            fixed[dim.name] = dim
    return fixed


def label_attrs(meta: DataMeta) -> dict[str, tuple[str, ...]]:
    """Return the fixed index labels stored on this field's primary array."""
    return {
        f"labels.{dim.name}": dim.labels
        for dim in fixed_dimensions((meta,)).values()
        if dim.labels is not None
    }


def check_labels(meta: DataMeta, array: DataArray) -> None:
    """Allow absent index labels, but reject a different order or content."""
    for key, expected in label_attrs(meta).items():
        if key in array.attrs and array.attrs[key] != expected:
            raise ValueError(f"/vars/{meta.name}: expected {key} {expected!r}")


def check_shape(
    meta: DataMeta,
    dims: tuple[str, ...],
    shape: tuple[int, ...],
    lengths: dict[str, int],
) -> None:
    """Register field lengths, raising ValueError for invalid or mismatched axes."""
    validate_dims(shape, dims)
    for fixed in fixed_dimensions((meta,)).values():
        expected = lengths.setdefault(fixed.name, fixed.size)
        if expected != fixed.size:
            raise ValueError(
                f"dimension {fixed.name!r}: expected length {fixed.size}, got {expected}"
            )
    for dim, size in zip(dims, shape, strict=True):
        expected = lengths.setdefault(dim, size)
        if size != expected:
            raise ValueError(
                f"dimension {dim!r}: expected length {expected}, "
                f"/vars/{meta.name} has length {size}"
            )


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
