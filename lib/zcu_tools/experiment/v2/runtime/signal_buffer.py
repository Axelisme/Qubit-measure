"""NumPy result array that notifies a Live callback on every write."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

from zcu_tools.experiment.v2.runtime._path import (
    copy_array_exact,
    require_same_shape,
    writable_view,
)
from zcu_tools.utils.func_tools import MinIntervalFunc, min_interval


class SignalBuffer:
    """Result array starting at NaN, with a throttled Live callback.

    Read the live data from array. Write a selection with buffer[i] = data or
    buffer[i] += data, using Python ints and slices; buffer[...] selects everything.
    A NumPy integer selecting a single cell raises ValueError.
    data must have the selection's exact shape (a number for one cell), otherwise
    ValueError leaves the array unchanged. += follows NumPy, so NaN stays NaN.
    Each write notifies on_update once with the full array. Pass the buffer or
    buffer[i] as out= to a run_acquire function to let it write there.

    shape gives the dimensions. update_interval is the largest fraction of time,
    in (0, 1], that on_update may spend drawing; writes arriving sooner are kept
    pending. None notifies on every write.
    """

    def __init__(
        self,
        shape: int | Sequence[int],
        *,
        dtype: DTypeLike = np.complex128,
        on_update: Callable[[NDArray[Any]], None] | None = None,
        update_interval: float | None = 0.1,
    ) -> None:
        dimensions = (shape,) if isinstance(shape, int) else tuple(shape)
        self.array: NDArray[Any] = np.full(dimensions, np.nan, dtype=dtype)
        self._on_update = on_update
        self._pending_update = False
        self._throttled_update = min_interval(
            self._notify_update if on_update is not None else None, update_interval
        )

    def __getitem__(self, index: Any) -> SignalSlot:
        """Select a writable range; ValueError when NumPy would return a copy."""
        parts = index if isinstance(index, tuple) else (index,)
        return SignalSlot(buffer=self, view=writable_view(self.array, parts))

    def __setitem__(self, index: Any, value: ArrayLike) -> None:
        """Write one exact-shape selection and notify with the full array."""
        self[index].set(np.asarray(value))

    def trigger_update(self, *, flush: bool = False) -> None:
        """Notify with the current array; flush draws now despite the throttle."""
        if self._throttled_update is None:
            return
        self._pending_update = True
        if flush and isinstance(self._throttled_update, MinIntervalFunc):
            self._throttled_update.flush(self.array)
        else:
            self._throttled_update(self.array)

    def flush_pending_update(self) -> None:
        """Deliver a throttled write, without repeating one already delivered.

        run_acquire functions arrange this for the end of their Schedule. After
        writing directly in a loop, call it once the Schedule has exited.
        """
        if self._pending_update:
            self.trigger_update(flush=True)

    def _notify_update(self, data: NDArray[Any]) -> None:
        if self._on_update is not None:
            self._on_update(data)
        self._pending_update = False


@dataclass(frozen=True)
class SignalSlot:
    """Writable selection of a SignalBuffer, obtained with buffer[index].

    view shares memory with buffer.array and has shape () for a single cell.
    Add with buffer[index] += value; += on a stored slot only computes the sum.
    """

    buffer: SignalBuffer
    view: NDArray[Any]

    def __add__(self, value: ArrayLike) -> NDArray[Any]:
        """Add an exact-shape operand without mutating the selected data."""
        # Python routes buffer[index] += value back through __setitem__ once.
        operand = np.asarray(value)
        require_same_shape(self.view, operand)
        return np.asarray(self.view + operand)

    def set(self, value: NDArray[Any]) -> None:
        """Write an identically shaped array and notify; mismatch raises ValueError."""
        copy_array_exact(self.view, value)
        self.buffer.trigger_update()
