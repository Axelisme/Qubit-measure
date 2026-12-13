"""Routing handoff for rows finalized within a timeline worker."""

from collections.abc import Callable, Mapping

import numpy as np
from numpy.typing import NDArray

from ._capture import CaptureRun
from ._dispatch import classify
from ._dispatch_plan import Dispatch, Selection
from ._planning import Geometry
from .kernel import Kernel, KernelContext


def deferred_selector(
    geometry: Geometry,
    kernels: Mapping[str, Kernel],
    context: KernelContext,
    dispatch: Dispatch,
    capture: CaptureRun | None,
) -> Callable[[NDArray[np.int64]], Dispatch]:
    """Resolve one worker's deferred timeline rows before it builds and applies.

    The worker passes only row indices. Selection uses the same model and
    acquire-wide cost plan as caller-side classification, not worker density.
    """

    def select(rows: NDArray[np.int64]) -> Dispatch:
        return classify(
            geometry,
            kernels,
            context,
            selection=Selection(
                rows,
                dispatch.shaped,
                dispatch.rejected,
                dispatch.two_tone_prices,
                dispatch.names,
                dispatch.plans,
                dispatch.fallbacks,
                dispatch.preconditions,
            ),
            trace=None if capture is None else capture.round(geometry, worker=True),
        )

    return select
