"""HDF5 field decoding for the fluxdep session format."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

import h5py
import numpy as np
from numpy.typing import NDArray


def text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"{field}: expected nonempty text")
    return value


def number(value: object, field: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{field}: expected a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field}: expected a finite number")
    return result


def require_unit(item: h5py.Group | h5py.Dataset, unit: str) -> None:
    if text(item.attrs["unit"], f"{item.name}/unit") != unit:
        raise ValueError(f"{item.name}: expected unit {unit!r}")


def read_number(group: h5py.Group, name: str) -> float:
    return number(group.attrs[name], f"{group.name}/{name}")


def read_optional_number(group: h5py.Group, name: str) -> float | None:
    return read_number(group, name) if name in group.attrs else None


def write_numbers(group: h5py.Group, **values: float | None) -> None:
    for name, value in values.items():
        if value is not None:
            group.attrs[name] = number(value, f"{group.name}/{name}")


def integer(value: object, field: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{field}: expected an integer")
    return int(value)


def boolean(value: object, field: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{field}: expected a boolean")
    return bool(value)


def group(parent: h5py.Group, name: str) -> h5py.Group:
    if not isinstance(parent.get(name, getlink=True), h5py.HardLink):
        raise ValueError(f"{parent.name}/{name}: expected a local group")
    value = parent[name]
    if not isinstance(value, h5py.Group):
        raise ValueError(f"{parent.name}/{name}: expected a group")
    return value


def dataset(parent: h5py.Group, name: str) -> h5py.Dataset:
    if not isinstance(parent.get(name, getlink=True), h5py.HardLink):
        raise ValueError(f"{parent.name}/{name}: expected a local dataset")
    value = parent[name]
    if not isinstance(value, h5py.Dataset) or value.is_virtual or value.external:
        raise ValueError(f"{parent.name}/{name}: expected a local dataset")
    return value


def require_array(array: object, kinds: str, ndim: int, field: str) -> NDArray[Any]:
    if (
        not isinstance(array, np.ndarray)
        or array.ndim != ndim
        or array.dtype.kind not in kinds
        or np.ma.isMaskedArray(array)
    ):
        raise ValueError(
            f"{field}: expected a {ndim}-D array with dtype kind in {kinds!r}"
        )
    return array


def require_finite_vector(values: object, field: str) -> NDArray[Any]:
    array = require_array(values, "iuf", 1, field)
    if not np.isfinite(array).all():
        raise ValueError(f"{field}: expected finite coordinates")
    return array


def read_array(
    parent: h5py.Group, name: str, kinds: str, ndim: int, *, unit: str | None = None
) -> NDArray[Any]:
    values = dataset(parent, name)
    field = f"{parent.name}/{name}"
    if unit is not None:
        require_unit(values, unit)
    return require_array(values[()], kinds, ndim, field)


def write_array(
    parent: h5py.Group, name: str, values: NDArray[np.generic], unit: str
) -> None:
    parent.create_dataset(name, data=values).attrs["unit"] = unit
