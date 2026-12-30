"""Guarded synchronous native Save commands for GUI and remote adapters."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, Protocol

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from zcu_tools.datafile import read_doc
from zcu_tools.experiment.artifacts import SaveReport, record_save
from zcu_tools.experiment.metadata import validate_run_metadata
from zcu_tools.gui.app.measure.catalog import ExperimentAccess
from zcu_tools.gui.app.measure.events.completion import SaveArtifactsFinishedPayload
from zcu_tools.gui.app.measure.events.tab import (
    TabInteractionChangedPayload,
    TabInteractionFact,
)
from zcu_tools.gui.expected_error import FailedPreconditionError
from zcu_tools.gui.session.context_types import CommandOrigin
from zcu_tools.gui.session.services.context import ContextService

if TYPE_CHECKING:
    from zcu_tools.gui.app.measure.state import State
    from zcu_tools.gui.event_bus import BaseEventBus as EventBus


@dataclass(frozen=True)
class SavedRunInfo:
    """One existing native file in the opened entry, not proof it can be loaded.

    data_path is its exact path. run_id, point, experiment, started_at,
    finished_at and completion come from RunMetadata/RunSnapshot. Times are the
    recorded instants, or None when unknown. completion is historical
    progress, including unknown, not a save status. metadata_error is None on a
    successful metadata read. Otherwise it contains the decoding/I/O diagnostic,
    run_id and experiment are empty, and unavailable point/times/completion are
    None. No values are inferred from directory names, file timestamps or ledger
    events. A successful metadata read does not validate data arrays.
    """

    run_id: str
    point: str | None
    experiment: str
    started_at: datetime | None
    data_path: Path
    finished_at: datetime | None = None
    completion: Literal["complete", "partial", "stopped", "unknown"] | None = None
    metadata_error: str | None = None


class SaveControlPort(Protocol):
    """Existing app-facing Save surface shared by GUI and remote adapters."""

    def list_saved_runs(self, *, point: str | None = None) -> tuple[SavedRunInfo, ...]:
        """List opened-entry runs/*/data.h5 files in directory-name order.

        None lists all points; a point label filters by the native snapshot.
        Metadata I/O/format failures remain rows with metadata_error and a
        selectable path. Read only metadata, not arrays or ledger events. No
        opened entry raises FailedPreconditionError(no_entry). Missing runs
        directories yield no rows. This query never creates folders or writes events.
        """
        ...

    def set_comment(self, tab_id: str, comment: str) -> None: ...

    def save_artifacts(
        self,
        tab_id: str,
        artifacts: Sequence[str] | None = None,
        *,
        comment: str | None = None,
        origin: CommandOrigin,
    ) -> SaveReport:
        """Rewrite the named artifacts, or everything the tab holds for None.

        Synchronous on State's owner thread, without a hardware lease or retry.
        comment=None retains the current one; an opened file's comment is read-only.
        Unknown tabs or artifacts, no result, a busy tab, or nothing to save raise
        FailedPreconditionError before any write. Failed outputs stay in the report;
        ledger errors propagate without a report.
        """
        ...


class _ListingSnapshot(BaseModel):
    model_config = ConfigDict(strict=True)
    point: str | None = None


# Metadata stores ISO text, which a strict model would refuse as a datetime.
_RecordedTime = Annotated[AwareDatetime, Field(strict=False)]


class _ListingMetadata(BaseModel):
    # Listing displays only these historical facts, not provenance or typed cfg.
    model_config = ConfigDict(strict=True)
    run_id: str = Field(min_length=1)
    experiment: str = Field(min_length=1)
    snapshot: _ListingSnapshot | None = None
    started_at: _RecordedTime | None = None
    finished_at: _RecordedTime | None = None
    completion: Literal["complete", "partial", "stopped", "unknown"] | None = None


def _saved_run_info(path: Path) -> SavedRunInfo:
    try:
        metadata = _ListingMetadata.model_validate(read_doc(path, "metadata"))
    except (KeyError, OSError, ValueError) as error:
        # Isolate a single unreadable file so selection still reaches Load errors.
        return SavedRunInfo("", None, "", None, path, metadata_error=str(error))
    return SavedRunInfo(
        run_id=metadata.run_id,
        point=metadata.snapshot.point if metadata.snapshot is not None else None,
        experiment=metadata.experiment,
        started_at=metadata.started_at,
        finished_at=metadata.finished_at,
        completion=metadata.completion,
        data_path=path,
    )


class SaveControlFacet:
    """Compose synchronous native Save commands and their owning service checks."""

    def __init__(
        self,
        *,
        state: State,
        bus: EventBus,
        access: ExperimentAccess,
        context: ContextService,
    ) -> None:
        """Inject State, publication bus, catalog gate and the opened-entry owner."""
        self._state = state
        self._bus = bus
        self._access = access
        self._context = context

    def list_saved_runs(self, *, point: str | None = None) -> tuple[SavedRunInfo, ...]:
        """Read native file metadata under SaveControlPort.list_saved_runs's contract."""
        entry = self._context.get_entry_info()
        if entry is None:
            raise FailedPreconditionError("No entry is opened", reason_code="no_entry")
        paths = sorted((entry.database_path / "runs").glob("*/data.h5"))
        runs = (_saved_run_info(path) for path in paths if path.is_file())
        return tuple(run for run in runs if point is None or run.point == point)

    def set_comment(self, tab_id: str, comment: str) -> None:
        """Update an idle tab's annotation and mark saved Run evidence dirty.

        Busy/unavailable tabs and opened files, whose comment is read-only, raise
        FailedPreconditionError without mutation; unknown tabs propagate their
        lookup error. An unchanged comment does nothing.
        """
        self._require_available(tab_id)
        run = self._state.get_tab(tab_id).run
        if comment != run.comment and run.source_path is not None:
            raise FailedPreconditionError("An opened file's comment is read-only")
        self._state.update_tab_comment(tab_id, comment)

    def save_artifacts(
        self,
        tab_id: str,
        artifacts: Sequence[str] | None = None,
        *,
        comment: str | None = None,
        origin: CommandOrigin,
    ) -> SaveReport:
        """Execute SaveControlPort.save_artifacts, then publish the outcome."""
        if not self._state.has_tab(tab_id):
            raise FailedPreconditionError(
                f"Unknown tab: {tab_id!r}", reason_code="unknown_tab"
            )
        run = self._state.get_tab(tab_id).run
        if run.result is None or run.layout is None:
            raise FailedPreconditionError(
                "No run result available to save.", reason_code="no_run_result"
            )
        self._require_available(tab_id)
        names = run.saves.select(artifacts)  # refuse before the comment changes
        metadata = validate_run_metadata(run.result.metadata)
        if comment is not None:
            self.set_comment(tab_id, comment)
        report = SaveReport(metadata.run_id, run.saves.save(names))
        if run.source_path is None and run.storage is not None:
            try:
                record_save(
                    run.storage.ledger, metadata, report.outputs, origin=origin.origin
                )
            except Exception:
                self._state.mark_unrecorded(tab_id, names)
                raise
        self._state.commit_save_report(tab_id, report)
        failed = [item for item in report.outputs if item.status == "failed"]
        self._bus.emit(
            TabInteractionChangedPayload(
                tab_id=tab_id,
                fact=(
                    TabInteractionFact.SAVE_FAILED
                    if failed
                    else TabInteractionFact.SAVE_SUCCEEDED
                ),
            )
        )
        error = "\n".join(f"{item.path}: {item.error}" for item in failed)
        self._bus.emit(
            SaveArtifactsFinishedPayload(
                tab_id=tab_id, error=error or None, report=report
            )
        )
        return report

    def _require_available(self, tab_id: str) -> None:
        self._access.require_available()
        if self._state.is_tab_busy(tab_id):
            raise FailedPreconditionError(f"Tab {tab_id!r} is busy")
