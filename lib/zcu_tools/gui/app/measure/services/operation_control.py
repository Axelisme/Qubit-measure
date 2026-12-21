"""App-facing generic operation control facet for driving adapters."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Protocol

from zcu_tools.gui.expected_error import FailedPreconditionError

if TYPE_CHECKING:
    from zcu_tools.gui.session.operation_handles import (
        ActiveOperation,
        AwaitResult,
        OperationHandles,
    )
    from zcu_tools.gui.session.pbar_host import ProgressBarModel
    from zcu_tools.gui.session.services.progress import ProgressService


class OperationControlPort(Protocol):
    """App-facing op-agnostic operation handle/progress surface."""

    def operation_result(self, operation_id: int) -> AwaitResult:
        """Read whether an operation has ended, from any thread, without waiting.

        A running operation returns reason='timeout'. Unknown or evicted handles
        raise KeyError. Reading takes the operation's queued events, so another
        thread blocked on the same operation may not be woken by its end.
        """
        ...

    def get_operation_progress(
        self, operation_id: int
    ) -> tuple[tuple[int, ProgressBarModel], ...]:
        """Return live progress bars for any operation id."""
        ...

    def elapsed_seconds(self, operation_id: int) -> float | None:
        """Read the operation lifetime from the existing handle registry."""
        ...

    def active_operations(self) -> tuple[ActiveOperation, ...]:
        """Owner-thread projection of every live operation, regardless of origin."""
        ...

    def cancel_operation(
        self, operation_id: int
    ) -> Literal["cancelling", "cancelled", "finished"]:
        """Cancel by handle, report terminal status, or raise a precondition error.

        Live handles without hooks raise not_cancellable; failed handles raise
        operation_failed. Unknown or evicted handles raise KeyError.
        """
        ...


class OperationControlFacet:
    """Composite adapter over operation handles and operation-scoped progress."""

    def __init__(
        self,
        *,
        handles: OperationHandles,
        progress: ProgressService,
    ) -> None:
        self._handles = handles
        self._progress = progress

    def operation_result(self, operation_id: int) -> AwaitResult:
        return self._handles.await_known_outcome(operation_id, 0)

    def get_operation_progress(
        self, operation_id: int
    ) -> tuple[tuple[int, ProgressBarModel], ...]:
        return self._progress.bars_for_operation(operation_id)

    def elapsed_seconds(self, operation_id: int) -> float | None:
        return self._handles.elapsed_seconds(operation_id)

    def cancel_operation(
        self, operation_id: int
    ) -> Literal["cancelling", "cancelled", "finished"]:
        """Address the existing domain hook by its live handle on the owner thread."""
        outcome = self._handles.known_outcome(operation_id)
        if outcome is not None:
            if outcome.status == "failed":
                raise FailedPreconditionError(
                    f"operation {operation_id} failed: {outcome.error or 'unknown failure'}",
                    reason_code="operation_failed",
                )
            return "cancelled" if outcome.status == "cancelled" else "finished"
        if not self._handles.has_cancel_hook(operation_id):
            raise FailedPreconditionError(
                f"operation {operation_id} has no cancellation point",
                reason_code="not_cancellable",
            )
        self._handles.cancel(operation_id)
        return "cancelling"

    def active_operations(self) -> tuple[ActiveOperation, ...]:
        """Read all live handles on the owner thread."""
        return self._handles.active_operations()
