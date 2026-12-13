"""Routing handoff for rows finalized within a timeline worker."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._capture import CaptureRun
from ._dispatch import classify
from ._dispatch_plan import Dispatch, Selection
from ._planning import Geometry
from .kernel import Kernel, KernelContext


@dataclass(frozen=True)
class TimelineSelector:
    """Resolve deferred or refused rows using one evolve's geometry and facts."""

    geometry: Geometry
    kernels: Mapping[str, Kernel]
    context: KernelContext
    capture: CaptureRun | None

    def select(self, selection: Selection) -> Dispatch:
        """Run the shared classifier; a live refusal starts at the original tail."""
        trace = (
            None
            if self.capture is None
            else self.capture.round(self.geometry, worker=True)
        )
        if (
            trace is not None
            and selection.remaining is not None
            and selection.names is not None
        ):
            trace.observe(
                str(selection.names[selection.rows[0]]), selection.rows, "rejected"
            )
        return classify(
            self.geometry, self.kernels, self.context, selection=selection, trace=trace
        )

    def after_refusal(
        self,
        dispatch: Dispatch,
        rows: NDArray[np.int64],
        live_input: NDArray[np.complex128],
    ) -> Dispatch:
        """Charge a live refusal and select one independent row with its actual input."""
        family = str(dispatch.names[rows[0]])
        self.context.work_plan.routing.reject(family, 1)
        return self.select(dispatch.selection(rows, live_input=live_input))

    def record_state_accepts(
        self,
        rows: NDArray[np.int64],
        dispatch: Dispatch,
    ) -> None:
        """Record the actual acceptance separately from its provisional offer."""
        if self.capture is not None and dispatch.state_offers:
            trace = self.capture.round(self.geometry, worker=True)
            for row in rows:
                if int(row) in dispatch.state_offers:
                    trace.observe(str(dispatch.names[row]), row[None], "accepted")
            trace.finish(dispatch.names)
