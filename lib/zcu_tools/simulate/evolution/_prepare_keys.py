"""Prepare-key ownership across independent engine timelines."""

from collections.abc import Collection, Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .kernel import Kernel, KernelContext, SegmentTable
from .secular import ModelSource
from .state import transform_density


@dataclass(frozen=True)
class KeyGroups:
    """Model-only keys and their lifetime within one dispatch selection.

    keys: unique opaque prepare keys in NumPy sorted order.
    representative: one global row per key, aligned with keys.
    rows: selected global rows in caller order.
    inverse: key index per selected row.
    counts: number of selected rows per key.
    shared: true only when a key occurs in more than one timeline.
    Arrays are acquire-local and must not be mutated by callers.
    """

    keys: NDArray[np.void]
    representative: NDArray[np.int64]
    rows: NDArray[np.int64]
    inverse: NDArray[np.int64]
    counts: NDArray[np.int64]
    shared: NDArray[np.bool_]

    def selections(self) -> Iterator[tuple[int, NDArray[np.int64]]]:
        """Yield key index and all its global rows without quadratic filtering."""
        if len(self.keys) == 1:
            yield 0, self.rows
            return
        order = np.argsort(self.inverse, kind="stable")
        offsets = np.r_[0, np.cumsum(self.counts)]
        for index in range(len(self.keys)):
            yield index, self.rows[order[offsets[index] : offsets[index + 1]]]


def bindable_input(
    table: SegmentTable, row: int, prefixes: Collection[int]
) -> tuple[int, int | None] | None:
    """Identify a common port and input before any density transformation.

    Callers must also match the preparation key in the same binding scope.
    A nonzero start needs a resolved prefix; absence of a prior drive alone
    does not certify the input. A None group in a pair denotes the source.
    Continuation inputs are point-local and are excluded by the caller.
    """
    group = None if table.prefix_group is None else table.prefix_group[row]
    if table.start_ns[row] != 0 and group not in prefixes:
        return None
    port = int(table.tone_port[row, 0]) if table.tone_port.shape[1] else -1
    return port, group


def binding_density(
    table: SegmentTable, row: int, group: int | None, source: ModelSource
) -> NDArray[np.complex128]:
    """Return a bindable source or resolved prefix in the row's energy basis.

    Use the group from bindable_input. Unknown prefix IDs raise KeyError.
    """
    initial = source.initial_density if group is None else table.prefix_inputs[group]
    level = tuple(int(v) for v in table.level[row])
    if not any(level):
        return initial
    dc = source.model((0,) * len(level))
    return transform_density(initial, dc.eigenvectors, source.model(level).eigenvectors)


def group_keys(
    kernel: Kernel, table: SegmentTable, rows: NDArray[np.int64], context: KernelContext
) -> KeyGroups:
    """Group model-only keys and distinguish cross-timeline sharing from repeats."""
    keys, first, inverse, counts = np.unique(
        kernel.prepare_keys(table, rows, context),
        return_index=True,
        return_inverse=True,
        return_counts=True,
    )
    shared = np.zeros(len(keys), dtype=bool)
    np.logical_or.at(
        shared,
        inverse,
        table.timeline[rows] != table.timeline[rows[first]][inverse],
    )
    return KeyGroups(keys, rows[first], rows, inverse, counts, shared)
