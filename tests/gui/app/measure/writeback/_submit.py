"""Submit one draft as the analysis pane of the writeback service."""

from zcu_tools.gui.app.measure.writeback import (
    PaneWrite,
    Submission,
    WritebackDraft,
    WritebackEdit,
    WritebackService,
)


def submit(
    service: WritebackService,
    draft: WritebackDraft,
    ids: tuple[str, ...] | None = None,
    *edits: WritebackEdit,
) -> Submission:
    """Write ids, or the checked items when None, after applying edits."""
    return service.submit([(draft, PaneWrite("analysis", ids, edits))])


def apply_items(
    service: WritebackService,
    draft: WritebackDraft,
    ids: tuple[str, ...] | None = None,
) -> list[str]:
    """Require a complete write and return the written item IDs in commit order."""
    result = submit(service, draft, ids)
    assert result.error is None
    return [item.id for item in result.items]
