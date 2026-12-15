"""Control J3 preview timeout and job delivery on the Qt owner thread."""

from collections.abc import Callable
from dataclasses import dataclass

from qtpy.QtCore import QTimer
from zcu_tools.gui.app.fluxdep.ui.interactive._twotone_preview import (
    TwoTonePreviewRequest,
    TwoTonePreviewResults,
)


@dataclass
class PreviewRequest:
    """Captured projection and its owner-loop delivery callbacks."""

    compute: TwoTonePreviewRequest
    on_done: Callable[[TwoTonePreviewResults], None]
    on_error: Callable[[Exception], None]


class PreviewQueue:
    """Control debounce expiry and keep submitted work separate from delivery.

    `requests` lists submitted jobs in order, including those already delivered.
    Expiring the timer submits work but does not run it or deliver a result.
    """

    def __init__(self) -> None:
        self.requests: list[PreviewRequest] = []
        self._timers: set[QTimer] = set()

    def arm_timer(self, timer: QTimer) -> None:
        """Remember a single-shot timer when the widget starts or restarts it."""
        assert timer.isSingleShot()
        self._timers.add(timer)

    def cancel_timer(self, timer: QTimer) -> None:
        """Forget the timer if it was pending."""
        self._timers.discard(timer)

    def expire_pending(self) -> None:
        """Emit the pending timeout, if any, on the current Qt owner thread."""
        if self._timers:
            [timer] = self._timers
            self._timers.remove(timer)
            timer.timeout.emit()

    def dispatch_through(self, count: int) -> PreviewRequest:
        """Return submitted request number `count` (1-based), expiring if needed."""
        if len(self.requests) < count:
            self.expire_pending()
        assert 1 <= count <= len(self.requests)
        return self.requests[count - 1]

    def submit(
        self,
        compute: TwoTonePreviewRequest,
        on_done: Callable[[TwoTonePreviewResults], None],
        on_error: Callable[[Exception], None],
    ) -> None:
        """Record work and callbacks without invoking any of them."""
        self.requests.append(PreviewRequest(compute, on_done, on_error))


def deliver_preview(
    compute: TwoTonePreviewRequest,
    on_done: Callable[[TwoTonePreviewResults], None],
    _on_error: Callable[[Exception], None],
) -> None:
    """Settle successful isolated widget previews as soon as they are submitted."""
    on_done(compute())
