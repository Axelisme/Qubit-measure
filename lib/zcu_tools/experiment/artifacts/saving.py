"""One Run's Save outcome and its ledger event."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import uuid4

from zcu_tools.resources.entry import (
    JsonValue,
    LedgerEvent,
    Origin,
    RecordsLedger,
    SavedOutput,
    SavedPayload,
)

from ..metadata import RunMetadata
from .artifact import OutputResult


@dataclass(frozen=True)
class SaveReport:
    """The latest Save of run_id: every file it tried to write, in order."""

    run_id: str
    outputs: tuple[OutputResult, ...]


def record_save(
    ledger: RecordsLedger,
    run: RunMetadata,
    outputs: tuple[OutputResult, ...],
    *,
    origin: Origin,
) -> None:
    """Append one saved event for run, with every file and whether it was written.

    Ledger errors propagate; the files stay.
    """
    saved = tuple(
        SavedOutput(
            artifact=item.artifact,
            path=str(item.path),
            status=item.status,
            error=item.error,
        )
        for item in outputs
    )
    documents: list[JsonValue] = [item.model_dump(mode="json") for item in saved]
    ledger.append(
        LedgerEvent(
            id=str(uuid4()),
            kind="saved",
            at=datetime.now(UTC).isoformat(),
            origin=origin,
            payload=SavedPayload(run_id=run.run_id, outputs=saved),
        ),
        record={
            "point": run.snapshot.point,
            "experiment": run.experiment,
            "outputs": documents,
        },
    )
