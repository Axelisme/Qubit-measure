"""Independent executions available to plateau and shaped cold quotes."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._planning import Geometry
from .kernel import KernelContext
from .workplan import FactKey


@dataclass(frozen=True)
class _Executions:
    prefix: NDArray[np.bool_]
    suffix: NDArray[np.bool_]


_EXECUTIONS = FactKey("single-tone-quote-executions", _Executions)


def publish_executions(
    context: KernelContext, prefix: NDArray[np.bool_], suffix: NDArray[np.bool_]
) -> None:
    """Freeze complete row membership before the first prefix can play."""
    prefix.setflags(write=False)
    suffix.setflags(write=False)
    context.work_plan.fact(_EXECUTIONS, lambda: _Executions(prefix, suffix))


def quote_rows(geometry: Geometry, context: KernelContext) -> NDArray[np.bool_]:
    """Borrow this Schedule's inventory in its own row coordinates.

    A prefix slice identifies one execution, not all rows with the same key.
    Model/period/table payloads and input bindings do not outlive a Schedule.
    Inspection does not execute prefixes; its quote covers the pending scope.
    """
    length = len(geometry.table.timeline)
    executions = context.work_plan.fact(
        _EXECUTIONS, lambda: _Executions(np.zeros(length, dtype=bool), geometry.pending)
    )
    if length == len(executions.suffix):
        return executions.suffix
    first = context.complete_row_offset
    return executions.prefix[first : first + length]
