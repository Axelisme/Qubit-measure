"""Hold submitted J3 preview jobs for deterministic owner-loop delivery."""

from collections.abc import Callable
from dataclasses import dataclass

from zcu_tools.gui.app.fluxdep.ui.interactive._twotone_preview import (
    TwoTonePreviewRequest,
    TwoTonePreviewResults,
)

from tests.gui._qt_waits import qt_until


@dataclass
class PreviewRequest:
    """Captured projection and its owner-loop delivery callbacks."""

    compute: TwoTonePreviewRequest
    on_done: Callable[[TwoTonePreviewResults], None]
    on_error: Callable[[Exception], None]


class PreviewQueue:
    """Hold submitted preview work to control public completion order."""

    def __init__(self) -> None:
        self.requests: list[PreviewRequest] = []

    def submit(
        self,
        compute: TwoTonePreviewRequest,
        on_done: Callable[[TwoTonePreviewResults], None],
        on_error: Callable[[Exception], None],
    ) -> None:
        self.requests.append(PreviewRequest(compute, on_done, on_error))


def deliver_preview(
    compute: TwoTonePreviewRequest,
    on_done: Callable[[TwoTonePreviewResults], None],
    _on_error: Callable[[Exception], None],
) -> None:
    """Settle successful isolated widget previews as soon as they are submitted."""
    on_done(compute())


def wait_for_requests(queue: PreviewQueue, count: int) -> None:
    # The mounted widget's pending debounce submits to this injected preview queue.
    qt_until(lambda: len(queue.requests) >= count, label="preview submission")
