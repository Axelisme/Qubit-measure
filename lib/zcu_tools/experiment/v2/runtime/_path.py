from __future__ import annotations

from collections.abc import Hashable, Mapping, MutableMapping
from numbers import Number
from typing import Any

import numpy as np
from numpy.typing import NDArray


def get_path(root: Any, path: tuple[Hashable, ...]) -> Any:
    target = root
    for depth, seg in enumerate(path):
        if isinstance(target, Mapping):
            target = target[seg]
        elif isinstance(target, list):
            if not isinstance(seg, int):
                raise ValueError(f"Expected int index for list, got {type(seg)}")
            target = target[seg]
        elif isinstance(target, np.ndarray):
            return writable_view(target, path[depth:])
        else:
            raise ValueError(f"Expected Mapping, list, or NDArray, got {type(target)}")
    return target


def copy_array_exact(target: NDArray[Any], value: NDArray[Any]) -> None:
    """Copy value into target without broadcasting, preserving NumPy casting rules.

    Raise ValueError with both shapes before writing when shapes differ.
    """
    require_same_shape(target, value)
    np.copyto(dst=target, src=value)


def require_same_shape(target: NDArray[Any], value: NDArray[Any]) -> None:
    """Reject broadcasting before a write or an addition changes the target."""
    if value.shape != target.shape:
        raise ValueError(
            "Array write requires matching shapes; "
            f"target shape={target.shape}, value shape={value.shape}"
        )


def set_target(target: Any, value: Any) -> None:
    if isinstance(target, MutableMapping):
        if not isinstance(value, Mapping):
            raise ValueError(f"Expected Mapping, got {type(value)}")
        target.update(value)
    elif isinstance(target, list):
        if not isinstance(value, list):
            raise ValueError(f"Expected list, got {type(value)}")
        target.clear()
        target.extend(value)
    elif isinstance(target, np.ndarray):
        if isinstance(value, np.ndarray):
            copy_array_exact(target, value)
        elif isinstance(value, Number):
            copy_array_exact(target, np.asarray(value))
        else:
            raise ValueError(f"Expected NDArray or number, got {type(value)}")
    else:
        raise ValueError(f"Expected Mapping, list, or NDArray, got {type(target)}")


def _indexed_array_value(array: NDArray[Any], index: tuple[Any, ...]) -> object:
    """Return the NumPy item, which may be an array view, copy, or scalar.

    NumPy indexing stubs infer an ndarray even for scalar integer indices.
    This boundary preserves the actual result for runtime shape discrimination.
    NumPy indexing failures propagate unchanged.
    """
    return array[index]


def writable_view(array: NDArray[Any], index: tuple[Any, ...]) -> NDArray[Any]:
    if not index:
        return array

    direct = _indexed_array_value(array, index)
    if isinstance(direct, np.ndarray):
        if not np.shares_memory(direct, array):
            raise ValueError("NDArray path indexing must select a writable view")
        return direct

    scalar_index: list[slice] = []
    for axis, part in enumerate(index):
        if not isinstance(part, int):
            raise ValueError("Scalar NDArray path indexing only supports integer axes")
        axis_size = array.shape[axis]
        normalized = part + axis_size if part < 0 else part
        if normalized < 0 or normalized >= axis_size:
            raise IndexError(f"index {part} is out of bounds for axis {axis}")
        scalar_index.append(slice(normalized, normalized + 1))

    return array[tuple(scalar_index)].reshape(())
