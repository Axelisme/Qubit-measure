"""Controller — the fluxdep-gui façade.

Holds the State, EventBus and domain services behind the commands used by the
Qt MainWindow. Services stay Qt-free: they mutate State and bump versions.
The Controller calls those services and emits events for the views.

It deliberately has NO measure concepts (run / analyze / writeback / context /
device / tab) — only the fluxdep pipeline actions.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from os.path import expanduser
from pathlib import Path
from typing import Literal

import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

from zcu_tools.analysis.fluxdep.cross_selection import CrossSelectionInputs
from zcu_tools.analysis.fluxdep.models import TransitionDict
from zcu_tools.analysis.fluxdep.onetone import OneTonePickState
from zcu_tools.analysis.fluxdep.search import DatabaseSearchResult, ParamBounds
from zcu_tools.analysis.fluxdep.twotone import TwoTonePickState
from zcu_tools.gui.app.analysis_project.core import ExportTarget
from zcu_tools.gui.app.analysis_project.native import NativeSpectrumSelection
from zcu_tools.gui.app.fluxdep.core import (
    ExportPlanner,
    FitExportReceipt,
    export_fluxdep_fit,
)
from zcu_tools.gui.app.fluxdep.event_bus import (
    ActiveSpectrumChangedPayload,
    EventBus,
    FitChangedPayload,
    FluxJumpChangedPayload,
    Payload,
    SearchSettingsChangedPayload,
    SelectionChangedPayload,
    SessionOpenedPayload,
    SpectrumAddedPayload,
    SpectrumChangedPayload,
    SpectrumDeviceChangedPayload,
    SpectrumOrderChangedPayload,
    SpectrumRemovedPayload,
)
from zcu_tools.gui.app.fluxdep.interactive import (
    FluxDepInteractiveOwner,
    FluxDepInteractivePorts,
)
from zcu_tools.gui.app.fluxdep.search import FluxDepSearchOwner, FluxDepSearchRuntime
from zcu_tools.gui.app.fluxdep.services.alignment import AlignmentService, PointsService
from zcu_tools.gui.app.fluxdep.services.fit import (
    FitService,
    PbarFactory,
    SearchInput,
)
from zcu_tools.gui.app.fluxdep.services.load import LoadService
from zcu_tools.gui.app.fluxdep.services.session import SessionService
from zcu_tools.gui.app.fluxdep.services.store import SelectionService, SpectrumStore
from zcu_tools.gui.app.fluxdep.services.viz import (
    FitDisplay,
    derive_fit_auto_limits,
    render_fit_result,
)
from zcu_tools.gui.app.fluxdep.state import FluxDepState, SpecType
from zcu_tools.gui.controller_base import BaseController
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.interactive.plugin import BackgroundSubmitter
from zcu_tools.gui.session.adapters.manual_owner_scheduler import ManualOwnerScheduler
from zcu_tools.gui.session.ports import OwnerScheduler
from zcu_tools.resources.fluxdep_session_file import FluxdepSearchSettings

logger = logging.getLogger(__name__)

SpectrumStage = Literal["loaded", "aligned", "sampled"]


@dataclass(frozen=True)
class SpectrumRow:
    """Published facts for one row in the spectrum list.

    name is the literal collection identifier; spec_type is OneTone or TwoTone.
    stage is the published state: "loaded" until
    alignment is committed (even with retained points), "aligned" once alignment
    is committed and sampling is not, and "sampled" once both are committed,
    including a zero-point completion. point_count is the nonnegative number of
    published annotated points. filter_excluded_count counts points omitted by
    the published region and joint downsampling. It is zero while points lack
    alignment.
    """

    name: str
    spec_type: SpecType
    stage: SpectrumStage
    point_count: int
    filter_excluded_count: int


class Controller(BaseController[FluxDepState, EventBus]):
    """Command façade over the fluxdep pipeline services."""

    def __init__(
        self,
        state: FluxDepState,
        *,
        simulation_root: Path = Path("Database/simulation"),
        interactive_owner: OwnerScheduler | None = None,
        interactive_background: BackgroundSubmitter | None = None,
        search_runtime: FluxDepSearchRuntime | None = None,
        export_planner: ExportPlanner | None = None,
    ) -> None:
        """Compose services and shared picker/search owners.

        interactive_owner schedules both owners on State's constructing thread;
        omitted uses a manual headless owner. interactive_background delivers
        picker work there; omitted rejects asynchronous alignment. Search uses
        its own search_runtime background/progress pair; None rejects operation
        start but permits synchronous search_database.
        simulation_root is the directory for default simulation databases and
        the initial Search DB chooser, not a source or predictor destination.
        export_planner supplies lab period fields when Export has a target. With
        no planner, only predictor exports without a target are available.
        """
        super().__init__(state, EventBus())
        self._simulation_root = simulation_root
        self._export_planner = export_planner
        self._load = LoadService(state)
        self._alignment = AlignmentService(state)
        self._points = PointsService(state)
        self._store = SpectrumStore(state)
        self._selection = SelectionService(state)
        self._sessions = SessionService(state)
        self._session_path: str | None = None
        self._session_dirty = False
        self._fit = FitService(state)
        owner = (
            interactive_owner
            if interactive_owner is not None
            else ManualOwnerScheduler()
        )
        self._search = FluxDepSearchOwner(
            state,
            self.bus,
            owner,
            self._fit,
            self.record_search_result,
            runtime=search_runtime,
        )
        self._interactive = FluxDepInteractiveOwner(
            state,
            self.bus,
            owner,
            ports=FluxDepInteractivePorts(
                background=interactive_background,
                publish_alignment=self.set_alignment,
                link_alignment=self.link_alignment,
                publish_points=self.set_points,
                publish_page_state=self.state.set_page_state,
                cross_selection_inputs=self.cross_selection_inputs,
                publish_selection=self.set_selection,
            ),
        )

    @property
    def interactive(self) -> FluxDepInteractiveOwner:
        """Return the owner shared by GUI and command-driven line picking."""
        return self._interactive

    @property
    def search(self) -> FluxDepSearchOwner:
        """Return the app-owned database search lifecycle."""
        return self._search

    @property
    def simulation_root(self) -> Path:
        """Directory containing the default search databases."""
        return self._simulation_root

    # --- spectrum collection --------------------------------------------

    def load_spectrum(
        self,
        filepath: str,
        spec_type: SpecType,
        device: str,
        alignment_source: str | None = None,
        *,
        transpose_axes: bool = False,
        selection: NativeSpectrumSelection | None = None,
    ) -> str:
        """Load a raw spectrum and return its absolute realpath identity.

        The stripped device name must be nonblank for either format. Native
        input needs explicit variable and axis selection; transpose applies
        only to Labber. Choose an eligible alignment_source to load already
        aligned and follow it; None leaves the new spectrum unaligned. Invalid
        inputs raise instead of emitting a SpectrumAddedPayload.
        """
        name = self._load.load_spectrum(
            filepath,
            spec_type,
            device,
            alignment_source,
            transpose_axes=transpose_axes,
            selection=selection,
        )
        self._emit_session_change(SpectrumAddedPayload(name=name))
        return name

    @property
    def session_path(self) -> str | None:
        """Return the last successful Open/Save path, or None before either."""
        return self._session_path

    @property
    def has_unsaved_changes(self) -> bool:
        """Report unsaved publications or committed J3 work pending on the owner."""
        self._state.assert_owner_thread()
        return self._session_dirty or self.interactive.computing()

    def open_session(self, filepath: str) -> None:
        """Open a v3 work at filepath, replacing the previous analysis on the owner.

        This does not open source spectra or a database. An unreadable
        or invalid session file raises OSError or ValueError and leaves the
        current work intact.
        """
        self._sessions.open(filepath)
        self._session_path = filepath
        self._session_dirty = False
        self._interactive.reset_session()
        self._search.reset_session()
        self._emit(SessionOpenedPayload())

    def remove_spectrum(self, name: str) -> None:
        self._store.remove_spectrum(name)
        self._emit_session_change(SpectrumRemovedPayload(name=name))

    def set_device(self, name: str, device: str) -> None:
        """Rename the loaded spectrum's device without invalidating the fit.

        Trim surrounding whitespace. Unknown names or a blank device raise
        InvalidInputError. An unchanged name neither publishes nor marks work dirty.
        """
        if self._store.set_device(name, device):
            self._emit_session_change(SpectrumDeviceChangedPayload(name=name))

    def set_spec_type(self, name: str, spec_type: SpecType) -> None:
        """Change a loaded spectrum's type, discarding its points and picker work.

        Keep its published alignment, links and Filter region. The change
        invalidates fit inputs. Invalid type or unknown name raises
        InvalidInputError; an unchanged type does nothing.
        """
        if self.state.set_spec_type(name, spec_type):
            self._emit_session_change(
                SpectrumChangedPayload(name=name, type_changed=True)
            )

    def move_spectrum(self, name: str, index: int) -> None:
        """Move a loaded spectrum to a zero-based position without invalidating fit.

        Unknown names and out-of-range indices raise InvalidInputError. A move
        keeps the active name and carries the jump marker with the spectrum.
        An unchanged position is a no-op.
        """
        if self._store.move_spectrum(name, index):
            self._emit_session_change(SpectrumOrderChangedPayload())

    def set_active_spectrum(self, name: str | None) -> None:
        self._store.set_active(name)
        self._emit(ActiveSpectrumChangedPayload(name=name))

    def list_spectrums(self) -> list[str]:
        return self._store.list_spectrums()

    def spectrum_rows(self) -> list[SpectrumRow]:
        """Return one SpectrumRow per spectrum in collection insertion order.

        Read published stages, point counts and Filter exclusion counts
        without changing State or interactive sessions. Off-owner calls raise
        RuntimeError.
        """
        self.state.assert_owner_thread()
        rows: list[SpectrumRow] = []
        blocked = (
            self.state.has_unaligned_points or self.state.filter_grid_issue is not None
        )
        kept = {} if blocked else self._selection.kept_points()
        for entry in self.state.spectrums.values():
            if not entry.aligned:
                stage: SpectrumStage = "loaded"
            elif entry.points_completed:
                stage = "sampled"
            else:
                stage = "aligned"
            mask = kept.get(entry.name)
            excluded = (
                entry.point_count - int(np.count_nonzero(mask))
                if mask is not None
                else 0
            )
            rows.append(
                SpectrumRow(
                    name=entry.name,
                    spec_type=entry.spec_type,
                    stage=stage,
                    point_count=entry.point_count,
                    filter_excluded_count=excluded,
                )
            )
        return rows

    # --- alignment / points ---------------------------------------------

    def set_alignment(
        self,
        name: str,
        flux_half: float,
        flux_int: float,
    ) -> list[str]:
        """Publish independent native lines and update followers, without changing points.

        Return invalidated downstream labels and notify after the entire update.
        Unknown name raises KeyError; invalid lines or axes raise ValueError
        without publishing or notifying.
        """
        return self._publish_alignment(
            name, lambda: self._alignment.set_alignment(name, flux_half, flux_int)
        )

    def link_alignment(self, name: str, source: str) -> list[str]:
        """Publish an eligible source's alignment and retarget existing followers.

        Return invalidated downstream labels and notify after the entire update.
        An ineligible source raises InvalidInputError, an unknown target raises
        KeyError, and invalid lines or axes raise ValueError without publishing.
        """
        return self._publish_alignment(
            name, lambda: self._alignment.link_alignment(name, source)
        )

    def alignment_source_candidates(self, name: str | None) -> list[str]:
        """List eligible source names in collection order, excluding name if given."""
        return self.state.alignment_source_candidates(name)

    def _publish_alignment(self, name: str, publish: Callable[[], None]) -> list[str]:
        before = self.state.pipeline_snapshot()
        followers = [
            entry.name
            for entry in self.state.spectrums.values()
            if entry.alignment_source == name
        ]
        publish()
        self._session_dirty = True
        invalidated = self.state.invalidated(before)
        for changed in (name, *followers):
            self._emit(SpectrumChangedPayload(name=changed))
        return invalidated

    def set_flux_jump(self, name: str, *, flux_jump: bool) -> None:
        """Mark or clear a jump before the named spectrum on the owner thread.

        Notify only when the value changes. Alignment and fit stay current.
        Unknown names raise InvalidInputError without publishing.
        """
        if self.state.get_spectrum(name).flux_jump == flux_jump:
            return
        self.state.set_flux_jump(name, flux_jump=flux_jump)
        self._emit_session_change(
            FluxJumpChangedPayload(name=name, flux_jump=flux_jump)
        )

    def set_points(
        self,
        name: str,
        dev_values: NDArray[np.float64],
        freqs: NDArray[np.float64],
        page_state: OneTonePickState | TwoTonePickState,
    ) -> list[str]:
        """Publish native device/GHz points and return this publication's invalidated labels.

        PointsService sorts native coordinates by device value without requiring
        alignment. page_state is the snapshot from the picker for this spectrum.
        Validation failures publish nothing. Capture downstream facts before
        emitting; reentrant subscribers cannot
        change this receipt. State and events remain committed if an emit fails.
        """
        before = self.state.pipeline_snapshot()
        self._points.set_points(name, dev_values, freqs, page_state)
        invalidated = self.state.invalidated(before)
        self._emit_session_change(SpectrumChangedPayload(name=name))
        return invalidated

    # --- cross-spectrum selection ---------------------------------------

    def derive_pointcloud(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return self._selection.derive_pointcloud()

    def cross_selection_inputs(self) -> CrossSelectionInputs:
        """Read current aligned grids and native points without plot backgrounds.

        Must run on the owner. Unaligned points raise FailedPreconditionError;
        spectra with no points do not contribute to the query.
        """
        return self._selection.cross_selection_inputs()

    def set_selection(
        self, regions: Mapping[str, NDArray[np.bool_]], min_distance: float
    ) -> list[str]:
        """Publish raw-grid masks and distance; return invalidated stage labels.

        regions is a mapping from spectrum name to a bool device × GHz mask.
        min_distance is the finite nonnegative threshold in joint normalized
        coordinates. Invalid input fails before publication. Capture facts
        before emitting; no rollback is claimed on emit failure.
        """
        before = self.state.pipeline_snapshot()
        self._selection.set_selection(regions, min_distance)
        invalidated = self.state.invalidated(before)
        self._emit_session_change(SelectionChangedPayload())
        return invalidated

    def _emit_session_change(self, payload: Payload) -> None:
        self._session_dirty = True
        self._emit(payload)

    # --- export ----------------------------------------------------------

    def save_session(self, filepath: str, *, replace: bool = False) -> str:
        """Save the published analysis to an explicit v3 path and return it.

        Include the latest valid Search form and the existing fit without running
        Search. On the owner thread, raise FailedPreconditionError while a committed
        TwoTone edit awaits publication. Existing files require replace=True.
        Only success updates the remembered path and clears unsaved changes.
        """
        if self.interactive.computing():
            raise FailedPreconditionError(
                "Wait for the current Sample calculation before saving."
            )
        result = self._sessions.save(filepath, replace_existing=replace)
        self._session_path = result
        self._session_dirty = False
        return result

    # --- database-search fit --------------------------------------------

    def set_search_settings(self, settings: FluxdepSearchSettings) -> None:
        """Remember persistable Search form settings on the owner thread.

        Raise ValueError for invalid v3 settings. Does not access the database,
        clear the fit, change the active search inputs or run Search. Emits
        SearchSettingsChanged only if the persisted settings changed.
        """
        if self._state.set_search_settings(settings):
            self._emit_session_change(SearchSettingsChangedPayload())

    def set_fit_params(
        self,
        search_db: str,
        bounds: ParamBounds,
        transitions: TransitionDict,
        r_f: float | None,
        sample_f: float | None,
    ) -> None:
        """Replace search inputs and clear any result; emit FitChanged once.

        Owner-thread command. search_db is the search database file, not
        any spectrum input or output directory. bounds holds EJ/EC/EL lower/upper limits
        in GHz. transitions holds native integer level-pair categories and
        optional r_f/sample_f values in GHz; separate frequencies are injected
        by the search kernel according to transitions_with_freqs. None clears
        a separate frequency. Unknown categories fail before I/O; nonempty
        pairs or dynamic categories read DB metadata to check level indices.
        Empty basic choices need no file. Invalid choices raise InvalidInputError;
        I/O errors propagate before publication. Frequency/bounds validation
        remains search-owned. This command does not start a search.
        """
        previous_settings = self._state.search_settings
        had_fit = self._state.fit.has_result
        self._fit.set_params(search_db, bounds, transitions, r_f, sample_f)
        if had_fit or self._state.search_settings != previous_settings:
            self._session_dirty = True
        self._emit(FitChangedPayload(has_result=self._state.fit.has_result))

    def selected_pointcloud(
        self,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return self._fit.selected_pointcloud()

    def fit_auto_limits(
        self,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return Show's ((flux_min, flux_max), (GHz_min, GHz_max)) on owner.

        Recorded search uses only its detached capture backgrounds/calibration
        and original search points, even when outdated. Before search or with a
        params-only result, use current published backgrounds and selected points.
        Empty sources yield a unit box, expanded by published frequency references.
        No State or Figure changes. Foreign threads and missing recorded capture
        raise RuntimeError; a fit result is not required.
        """
        self.state.assert_owner_thread()
        fit = self.state.fit
        fluxs, freqs = (
            (fit.result_fluxs, fit.result_freqs)
            if fit.result is not None
            else self.selected_pointcloud()
        )
        return derive_fit_auto_limits(fit, self.state.spectrums, fluxs, freqs)

    def render_fit(
        self,
        figure: Figure,
        *,
        xlim: tuple[float, float] | None = None,
        ylim: tuple[float, float] | None = None,
        show_const_freq: bool = True,
        plot_transitions: TransitionDict | None = None,
    ) -> None:
        """Draw the native Show overlay into caller-owned figure on owner thread.

        Uses the recorded search's detached backgrounds/calibration and original
        points, even when stale; params-only results use current published sources
        and selected points. Does not publish state.
        Limits are normalized flux and GHz; None derives native auto limits.
        plot_transitions overrides the displayed lines only; None uses fit choices.
        show_const_freq toggles reference lines. Figure contents are replaced.
        Recorded search points keep their original coordinates and attribution;
        later selection changes cannot shift their colors/outlier markers. The
        title lists State's stale reasons. Missing result raises
        FailedPreconditionError(no_fit_result); simulation
        and render errors propagate.
        """
        self.state.assert_owner_thread()
        fit = self.state.fit
        if fit.params is None:
            raise FailedPreconditionError(
                "no fit result to render", reason_code="no_fit_result"
            )
        fluxs, freqs = (
            (fit.result_fluxs, fit.result_freqs)
            if fit.result is not None
            else self.selected_pointcloud()
        )
        display = FitDisplay(
            xlim=xlim,
            ylim=ylim,
            show_const_freq=show_const_freq,
            plot_transitions=plot_transitions,
            stale_reasons=tuple(self.state.fit_stale_reasons),
        )
        render_fit_result(figure, fit, self.state.spectrums, fluxs, freqs, display)

    def capture_search(self) -> SearchInput:
        """Capture detached search inputs on State's owner; invalid inputs raise."""
        return self._fit.capture_search()

    def compute_search(
        self,
        inputs: SearchInput,
        *,
        pbar_factory: PbarFactory | None = None,
        cancel_requested: Callable[[], bool] | None = None,
    ) -> DatabaseSearchResult:
        """Compute only from detached inputs returned by capture_search.

        Safe on a worker; no live State reads/writes or publication. Use
        record_search_result on the owner to commit. pbar_factory optionally
        supplies progress. cancel_requested is a quick thread-safe predicate;
        True at a kernel checkpoint raises SearchCancelled without a result.
        None disables cancellation. Other failures propagate. In-flight
        HDF5/Numba work may delay the next cancellation checkpoint.
        """
        return self._fit.compute_search(
            inputs, pbar_factory=pbar_factory, cancel_requested=cancel_requested
        )

    def record_search_result(
        self, result: DatabaseSearchResult, inputs: SearchInput
    ) -> None:
        """Publish result with the exact SearchInput used to compute it, on owner.

        inputs carries detached original normalized-flux/GHz coordinates, point
        order and captured dependency versions. It is not reconstructed from
        live State. A capture from work replaced by Open raises
        FailedPreconditionError. Shape failures raise without a fact.
        """
        if inputs.session_revision != self.state.session_revision:
            raise FailedPreconditionError("Search belongs to a different session.")
        self._fit.record_result(result, inputs)
        self._emit_session_change(FitChangedPayload(has_result=True))

    def search_database(
        self,
        *,
        pbar_factory: PbarFactory | None = None,
        cancel_requested: Callable[[], bool] | None = None,
    ) -> DatabaseSearchResult:
        """Synchronous convenience: compute the search then record it.

        Captures inputs, computes and commits inline on State's owner thread,
        without an operation token. Use search.start for background execution.
        pbar_factory optionally supplies progress;
        cancel_requested is a quick worker-safe predicate. True at a kernel
        checkpoint raises SearchCancelled and does not publish a fit result or
        fact. None disables cancellation. Other failures propagate. In-flight
        HDF5/Numba work may delay cancellation observation.
        """
        inputs = self.capture_search()
        result = self._fit.compute_search(
            inputs,
            pbar_factory=pbar_factory,
            cancel_requested=cancel_requested,
        )
        self.record_search_result(result, inputs)
        return result

    def exportable_fit_params(self) -> tuple[float, float, float]:
        """Return the current GHz fit if export is ready, even if the fit is stale.

        Owner-thread only. Raise FailedPreconditionError during Search or Sample
        computation, or if there is no fit or no aligned spectrum. Selection
        masks and point counts do not affect readiness.
        """
        self._state.assert_owner_thread()
        activity = self.search.current
        if activity is not None and activity.status == "pending":
            raise FailedPreconditionError(
                "Wait for Search to finish before exporting.",
                reason_code="search_running",
            )
        if self.interactive.computing():
            raise FailedPreconditionError(
                "Wait for Sample to finish before exporting.",
                reason_code="picker_computing",
            )
        params = self.state.fit.params
        if params is None:
            raise FailedPreconditionError(
                "Run Search before exporting.", reason_code="no_fit_result"
            )
        if not any(entry.aligned for entry in self.state.spectrums.values()):
            raise FailedPreconditionError(
                "Align at least one spectrum before exporting.",
                reason_code="no_aligned_spectrum",
            )
        return params

    def export_params(
        self, predictor_path: str, target: ExportTarget | None = None
    ) -> FitExportReceipt:
        """Write the current fit to a predictor and optionally update global.

        predictor_path is nonblank and its parent must exist. target is the
        selected entry and qubit, or None for predictor-only export. On the
        owner thread, require a fit and at least one aligned spectrum; reject
        busy Search or Sample. A stale fit is still usable. Validation and I/O
        errors propagate. Global commits first and survives predictor failure.
        """
        params = self.exportable_fit_params()
        if not predictor_path.strip():
            raise InvalidInputError("Enter a predictor path.")
        return export_fluxdep_fit(
            Path(expanduser(predictor_path.strip())),
            params,
            self._sessions.capture_spectrums(),
            target=target,
            planner=self._export_planner,
        )
