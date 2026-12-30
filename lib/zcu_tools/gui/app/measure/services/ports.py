"""Narrow ports for boundaries that need isolation (ADR-0067).

Application services can collaborate through directional commands. At shared/app
or owner boundaries, a consumer may use a port instead of taking a concrete
service or infrastructure dependency. These structural ``Protocol``s declare
only what the consumer uses; an existing implementer need not inherit the port.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Protocol,
    runtime_checkable,
)

from pydantic import JsonValue

from zcu_tools.experiment.artifacts import ArtifactRef
from zcu_tools.gui.app.measure.artifacts import SaveStatus
from zcu_tools.gui.form import FormPath

if TYPE_CHECKING:
    from zcu_tools.experiment.metadata import RecordedRunSelection
    from zcu_tools.gui.app.measure.adapter import AdapterCapabilities
    from zcu_tools.gui.app.measure.artifacts import ArtifactSectionSnapshot
    from zcu_tools.gui.app.measure.state import (
        TabInteractionState,
    )
    from zcu_tools.gui.app.measure.writeback import WritebackItem
    from zcu_tools.plotting.figures import FigureCollection

    from .tab_input import TabInput
    from .workspace_types import WorkspaceTab


@dataclass(frozen=True, slots=True)
class RunPaneSnapshot:
    """Current Run and confirmed persistence identity.

    result is the adapter-owned record or None; source_path is the loaded file
    or None. source_operation_id identifies the publishing acquisition or failed
    Run's request facts, not result availability; None after Load. run_id is None until at least one persistent output succeeds;
    it survives failed resaves, but does not survive Run replacement.
    acquisition_run_id is the fixed Run/Load metadata identity before any Save;
    None means no recorded acquisition identity, not unsaved data.
    source_selection is the independently readable historical Entry/Point for
    this Run/Load, or None if there is no snapshot mapping. It is not the live binding.
    stop_requested is True when the frontend sent an accepted Stop or selector
    cancel during this Run. It does not describe completeness or success, and
    does not include core-owned stops. Replacement resets it to False.
    """

    result: object | None
    source_path: str | None
    source_operation_id: int | None = None
    run_id: str | None = None
    acquisition_run_id: str | None = None
    stop_requested: bool = False
    # Fixed Load source diagnostic, or None for a readable source/non-Load.
    analysis_source_issue: str | None = None
    source_selection: RecordedRunSelection | None = None


@dataclass(frozen=True, slots=True)
class AnalysisPaneSnapshot:
    """Primary analysis projection.

    has_result is the State-owned presence fact, including figures-only results
    and published empty figure collections. It is independent of admission.
    summary_lines are the published operator lines, or () if none apply.
    """

    params: object | None
    result: object | None
    figures: FigureCollection | None
    writeback_items: tuple[WritebackItem, ...]
    has_result: bool
    has_writeback_draft: bool = False
    source_operation_id: int | None = None
    result_params: object | None = None
    # Why this publication offers no proposals, or () when nothing was omitted.
    unavailable_reasons: tuple[str, ...] = ()
    # This publication replaced a nonempty collection in this Run's same pane.
    figures_replaced: bool = False
    summary_lines: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PostAnalysisPaneSnapshot:
    """Post-analysis projection.

    has_result is the State-owned presence fact, including figures-only results
    and published empty figure collections. It is independent of admission.
    """

    params: object | None
    result: object | None
    figures: FigureCollection | None
    writeback_items: tuple[WritebackItem, ...]
    has_result: bool
    has_writeback_draft: bool = False
    source_operation_id: int | None = None
    result_params: object | None = None
    # Why this publication offers no proposals, or () when nothing was omitted.
    unavailable_reasons: tuple[str, ...] = ()
    # This publication replaced a nonempty collection in this Run's same pane.
    figures_replaced: bool = False


@dataclass(frozen=True, slots=True)
class SavePaneSnapshot:
    """Current annotation and how the Data tab presents this tab's outputs.

    comment is the annotation draft. display_bases are the directories output
    paths are shown relative to: the parents of the Run's own result and
    database roots (so "Database/<entry>/runs/…" and "result/<entry>/…"), or
    () when the Run has no saved-point storage. saves_to_entry is False when
    the adapter declares no persistence (experiment_tag is None), so the Data
    tab can say why nothing is saveable. Destinations belong to outputs.
    """

    comment: str = ""
    display_bases: tuple[Path, ...] = ()
    saves_to_entry: bool = True


@dataclass(frozen=True)
class TabSnapshot:
    """Immutable full-state snapshot of one tab (contract-layer DTO).

    Render (``TabService.get_snapshot``) populates every field. cfg_input is
    detached raw input for live observation, not persistence wire JSON. Restore
    uses WorkspaceTab with the shared FormInput codec instead. Pane-owned
    read models (run/analysis/post_analysis/save/artifacts) are the only
    runtime/read-model contract — no flat projections for legacy callers.
    """

    adapter_name: str
    cfg_input: dict[str, JsonValue]
    tab_id: str | None = None
    interaction: TabInteractionState | None = None
    capabilities: AdapterCapabilities | None = None
    run: RunPaneSnapshot | None = None
    analysis: AnalysisPaneSnapshot | None = None
    post_analysis: PostAnalysisPaneSnapshot | None = None
    save: SavePaneSnapshot | None = None
    artifacts: tuple[ArtifactSectionSnapshot, ...] = ()

    @property
    def has_unsaved_data(self) -> bool:
        """Whether closing this tab would lose measurement data.

        True when the acquired data is not completely Saved. Loaded data is
        already in its source file, so it is never unsaved, even while the Data
        tab offers to write a copy under the current roots.
        """
        if self.run is not None and self.run.source_path is not None:
            return False
        return any(
            artifact.ref == ArtifactRef("run", "measurement_data")
            and artifact.status is not SaveStatus.SAVED
            for section in self.artifacts
            for artifact in section.artifacts
        )


@dataclass(frozen=True)
class RestoreIssue:
    """One rejected tab during live workspace reload (adapter missing / cfg invalid)."""

    subject: str
    message: str


@dataclass(frozen=True)
class RestoreDroppedInputs:
    """Compatible restoration kept a tab but discarded these authored input paths.

    adapter_name identifies the persisted experiment. paths are model-field paths,
    with integer indexes when FormState reports them; they are never wire strings.
    """

    adapter_name: str
    paths: tuple[FormPath, ...]


@dataclass(frozen=True)
class RestoreReport:
    """Outcome of live RAM workspace reload: how many tabs restored, and the
    per-tab rejections to surface to the user."""

    restored_tabs: int
    rejected_tabs: tuple[RestoreIssue, ...]
    # Successfully restored tabs may discard incompatible leaves, grouped by adapter.
    dropped_inputs: tuple[RestoreDroppedInputs, ...] = ()


@runtime_checkable
class TabLifecyclePort(Protocol):
    """Tab create/restore/close + cfg as commanded by ``WorkspaceService``.

    ``WorkspaceService`` orchestrates the tab lifecycle (one-way command); it
    depends on this narrow port to isolate the tab lifecycle command surface
    across the workspace/tab owner boundary (ADR-0067). This is a directional
    service command, not a ban on service collaboration.
    """

    def new_tab(
        self,
        adapter_name: str,
        from_dict: WorkspaceTab | None = None,
        *,
        input: TabInput | None = None,
        allow_factory_failure: bool = False,
    ) -> str:
        """Create or restore a tab using the current session sources.

        allow_factory_failure is reserved for open_tab_from_file: keep an
        unavailable form resource if adapter.make_form fails. Other preparation
        errors propagate before publication; no empty Form or cfg is supplied.
        """
        ...

    def close_tab(self, tab_id: str) -> None: ...
    def dropped_input_paths(self, tab_id: str) -> tuple[FormPath, ...]:
        """Return paths discarded when creating this tab from saved Form input."""
        ...
