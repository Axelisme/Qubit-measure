"""Fluxdep-owned interactive contexts, independent of Qt presentation."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from zcu_tools.analysis.fluxdep.cross_selection import (
    CrossSelectionBackground,
    CrossSelectionInputs,
    CrossSelectionSpectrum,
    CrossSelectionState,
)
from zcu_tools.analysis.fluxdep.line_state import (
    FluxPickAnalysis,
    FluxPickState,
    analyze_flux_pick,
    fold_initial_lines,
)
from zcu_tools.analysis.fluxdep.onetone import (
    OneToneInputs,
    OneTonePickState,
    analyze_onetone_pick,
)
from zcu_tools.analysis.fluxdep.processing import cast2real_and_norm
from zcu_tools.analysis.fluxdep.twotone import (
    TwoTonePickResult,
    TwoTonePickState,
)
from zcu_tools.analysis.fluxdep.twotone_detect import TwoToneInputs
from zcu_tools.gui.app.fluxdep import publication_status
from zcu_tools.gui.app.fluxdep.cross_selection import CrossSelectionPlugin
from zcu_tools.gui.app.fluxdep.event_bus import (
    ActiveSpectrumChangedPayload,
    EventBus,
    InteractiveChangedPayload,
    InteractiveKind,
    SpectrumChangedPayload,
    SpectrumRemovedPayload,
)
from zcu_tools.gui.app.fluxdep.onetone import OneTonePickPlugin
from zcu_tools.gui.app.fluxdep.state import (
    SELECTION_VERSION_KEY,
    SPECTRUM_SET_VERSION_KEY,
    FluxDepState,
    spectrum_version_key,
)
from zcu_tools.gui.app.fluxdep.twotone import TwoTonePickPlugin
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.interactive.flux_pick import SharedFluxPickPlugin
from zcu_tools.gui.interactive.plugin import BackgroundSubmitter
from zcu_tools.gui.interactive.session import Session
from zcu_tools.gui.session.ports import BackgroundError, OwnerScheduler

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _SelectionBackground:
    """Cached plot background tied to the raw axes and signals."""

    raw_fluxs: NDArray[np.float64]
    raw_signals: NDArray[np.complex128]
    background: CrossSelectionBackground


@dataclass(frozen=True, slots=True)
class LinePickContext:
    """Live context owned by FluxDepInteractiveOwner, not by its widgets.

    spectrum_name identifies the literal spectrum whose captured arrays are used.
    plugin supplies shared device-axis commands and the accepted alignment result.
    session is the sole committed state; old contexts retain readable snapshots
    after cancellation but reject writes.
    """

    spectrum_name: str
    plugin: SharedFluxPickPlugin[FluxPickAnalysis]
    session: Session[FluxPickState]


@dataclass(frozen=True, slots=True)
class OneTonePickContext:
    """Live OneTone selection on the captured native device/GHz grid.

    spectrum_name identifies the OneTone spectrum. plugin supplies threshold
    actions and native point results. session holds the committed threshold
    and peak indices, with single-level undo.
    """

    spectrum_name: str
    plugin: OneTonePickPlugin
    session: Session[OneTonePickState]


@dataclass(frozen=True, slots=True)
class TwoTonePickContext:
    """Live TwoTone selection owned by the app rather than presentation.

    spectrum_name identifies the TwoTone spectrum. plugin owns the native
    device/GHz inputs and actions. session holds committed mask/settings/tools
    and single-level undo.
    """

    spectrum_name: str
    plugin: TwoTonePickPlugin
    session: Session[TwoTonePickState]


@dataclass(frozen=True, slots=True)
class CrossSelectionContext:
    """Live global Filter. read_inputs queries current grids, points and backgrounds.

    plugin owns Actions. session holds regions, distance, tool and single-level Undo.
    """

    plugin: CrossSelectionPlugin
    session: Session[CrossSelectionState]
    read_inputs: Callable[[], CrossSelectionInputs]


InteractiveContext = (
    LinePickContext | OneTonePickContext | TwoTonePickContext | CrossSelectionContext
)


@dataclass(frozen=True, slots=True)
class _BeginCheckpoint:
    """Owner admission captured before the first invalidating context query.

    next_context_id is the existing identity allocation frontier, not a Session
    edit revision. source_versions records collection, selection and spectrum
    resource keys with their versions. Display selection is not an input guard.
    """

    next_context_id: int
    source_versions: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class ActiveInteractiveContext:
    """Live owner reference, not a detached numerical snapshot.

    context_id is a positive monotonic identity within one owner lifetime.
    Reused begin preserves it; retirement never permits its reuse.
    context contains the domain plugin and authoritative Session. Its input may
    later close while snapshots remain readable. Access requires the owner loop.
    """

    context_id: int
    context: InteractiveContext

    @property
    def kind(self) -> InteractiveKind:
        """Domain picker kind: line, onetone, twotone, or joint selection."""
        if isinstance(self.context, LinePickContext):
            return "line"
        if isinstance(self.context, OneTonePickContext):
            return "onetone"
        if isinstance(self.context, TwoTonePickContext):
            return "twotone"
        return "selection"

    @property
    def spectrum_name(self) -> str | None:
        """Picker source identity, or None for the joint-cloud selection."""
        return (
            None
            if isinstance(self.context, CrossSelectionContext)
            else self.context.spectrum_name
        )


@dataclass(frozen=True, slots=True)
class _TwoToneJob:
    """Requested point inputs, also used to identify the current delivery."""

    state: TwoTonePickState
    status: publication_status.PageStatus


def _same_point_inputs(first: TwoTonePickState, second: TwoTonePickState) -> bool:
    return first.params == second.params and np.array_equal(first.mask, second.mask)


@dataclass(frozen=True, slots=True)
class FluxDepInteractivePorts:
    """Runtime collaborators for app-owned picking and joint-cloud selection.

    background delivers computation on the owner loop; None rejects background work.
    publish_alignment receives spectrum name and native device half/integer lines.
    link_alignment receives target name and the independent spectrum it will follow.
    publish_points receives name, native device/GHz arrays and the page snapshot.
    publish_page_state writes brush changes without updating points or versions.
    PointsService owns native coordinate sorting. cross_selection_inputs queries the current grids,
    points and bounds, without plot backgrounds. publish_selection receives
    raw-grid masks by name and the normalized distance; Controller owns its
    single version bump and event. Publication errors propagate without rollback.
    """

    background: BackgroundSubmitter | None
    publish_alignment: Callable[[str, float, float], list[str]]
    link_alignment: Callable[[str, str], list[str]]
    publish_points: Callable[
        [
            str,
            NDArray[np.float64],
            NDArray[np.float64],
            OneTonePickState | TwoTonePickState,
        ],
        list[str],
    ]
    publish_page_state: Callable[[str, OneTonePickState | TwoTonePickState], None]
    cross_selection_inputs: Callable[[], CrossSelectionInputs]
    publish_selection: Callable[[Mapping[str, NDArray[np.bool_]], float], list[str]]


class FluxDepInteractiveOwner:
    """Own live Align and Sample contexts per spectrum and one global Filter.

    Edits publish without closing their sessions. Selections and Undo survive
    presentation changes and other publications. TwoTone publishes only the
    latest background result. Removing a spectrum retires its contexts;
    dispose closes all.
    """

    def __init__(
        self,
        state: FluxDepState,
        bus: EventBus,
        owner: OwnerScheduler,
        *,
        ports: FluxDepInteractivePorts,
    ) -> None:
        """Capture State, bus and typed runtime ports on the supplied owner loop.

        ports defines background delivery, read ordering and Controller-owned
        publication contracts. See FluxDepInteractivePorts for units/array shapes.
        State is not copied; captured analysis inputs are copied when beginning.
        Off-owner construction/access raises RuntimeError. Views do not own input.
        """
        self._state = state
        self._bus = bus
        self._owner = owner
        self._require_owner()
        self._background = ports.background
        self._publish_alignment = ports.publish_alignment
        self._link_alignment = ports.link_alignment
        self._selecting_line_source: set[str] = set()
        self._publish_points = ports.publish_points
        self._publish_page_state = ports.publish_page_state
        self._twotone_jobs: dict[str, _TwoToneJob] = {}
        self._publication_failures = publication_status.SyncPublicationFailures()
        self._cross_selection_inputs = ports.cross_selection_inputs
        self._publish_selection = ports.publish_selection
        self._contexts: dict[tuple[str, InteractiveKind], ActiveInteractiveContext] = {}
        self._displayed: dict[str, InteractiveKind] = {}
        self._twotone_inputs: dict[str, TwoToneInputs] = {}
        self._selection_context: ActiveInteractiveContext | None = None
        self._view_selection = False
        self._selection_backgrounds: dict[str, _SelectionBackground] = {}
        self._next_context_id = 1
        self._context_subscriptions: dict[int, tuple[Callable[[], None], ...]] = {}
        self._disposed = False
        self._subscriptions: tuple[Callable[[], None], ...] = (
            bus.subscribe(
                ActiveSpectrumChangedPayload, self._on_active_changed
            ).unsubscribe,
            bus.subscribe(
                SpectrumRemovedPayload, self._on_spectrum_removed
            ).unsubscribe,
            bus.subscribe(
                SpectrumChangedPayload, self._sync_published_lines
            ).unsubscribe,
        )

    def _require_owner(self) -> None:
        if not self._owner.is_owner_thread():
            raise RuntimeError("interactive owner access must run on the owner loop")

    def inspect_selection(self) -> ActiveInteractiveContext | None:
        """Read global Filter identity, never a spectrum or displayed picker.

        Return None before Filter opens or after disposal. Reads do not open
        input, consume Undo or change display.
        Owner-loop access is required; off-owner calls raise RuntimeError.
        """
        self._require_owner()
        return (
            self._selection_context
            if self.current_cross_selection() is not None
            else None
        )

    def inspect(self, name: str | None = None) -> ActiveInteractiveContext | None:
        """Read the last picker used for a named spectrum, or the displayed context.

        Every string, including "selection", addresses only that spectrum.
        inspect_selection reads global Filter regardless of display. Unknown
        names and absent contexts return None, without opening a Session.
        Invalidated or closed input is retired; valid reads do not change input,
        display, Undo or publication. Off-owner access raises RuntimeError.
        """
        self._require_owner()
        if name is None and self._view_selection:
            return self.inspect_selection()
        key = self._state.active_spectrum if name is None else name
        kind = self._displayed.get(key) if key is not None else None
        if key is None or kind is None:
            return None
        return self._inspect_spectrum(key, kind)

    def _inspect_spectrum(
        self, name: str, kind: InteractiveKind
    ) -> ActiveInteractiveContext | None:
        active = self._contexts.get((name, kind))
        if active is None:
            return None
        try:
            self._state.get_spectrum(name)
            active.context.session.ensure_input_open()
        except (InvalidInputError, FailedPreconditionError):
            self._retire_spectrum_context(name, kind)
            return None
        return active

    def _capture_begin_checkpoint(self) -> _BeginCheckpoint:
        """Capture admission before a query or retirement can notify callbacks."""
        source_keys = (
            SPECTRUM_SET_VERSION_KEY,
            SELECTION_VERSION_KEY,
            *(spectrum_version_key(name) for name in self._state.spectrums),
        )
        return _BeginCheckpoint(
            self._next_context_id,
            tuple((key, self._state.version.get(key)) for key in source_keys),
        )

    def _check_begin_checkpoint(self, checkpoint: _BeginCheckpoint) -> None:
        """Reject callback-created input, disposal or changed captured sources."""
        if (
            self._disposed
            or self._next_context_id != checkpoint.next_context_id
            or any(
                self._state.version.get(key) != version
                for key, version in checkpoint.source_versions
            )
        ):
            raise FailedPreconditionError("owner changed during context retirement")

    def _install_context(self, context: InteractiveContext) -> ActiveInteractiveContext:
        active = ActiveInteractiveContext(self._next_context_id, context)
        self._next_context_id += 1
        if isinstance(context, CrossSelectionContext):
            self._selection_context = active
        else:
            self._contexts[(context.spectrum_name, active.kind)] = active
            self._displayed[context.spectrum_name] = active.kind
        self._view_selection = isinstance(context, CrossSelectionContext)
        if isinstance(context, CrossSelectionContext):

            def selection_committed() -> None:
                self._publish_filter(context.session.snapshot())
                self._updated(active)

            subscriptions = [context.session.subscribe(selection_committed)]
        elif isinstance(context, LinePickContext):

            def line_committed() -> None:
                self._publish_line(context.spectrum_name, context.session.snapshot())
                self._updated(active)

            subscriptions = [
                context.session.subscribe(line_committed),
                context.plugin.subscribe_alignment(
                    lambda _busy, _error: self._updated(active)
                ),
            ]
        elif isinstance(context, OneTonePickContext):

            def onetone_committed() -> None:
                self._publish_onetone(context)
                self._updated(active)

            subscriptions = [context.session.subscribe(onetone_committed)]
        else:
            subscriptions = [
                context.session.subscribe(lambda: self._publish_twotone(context))
            ]
        self._context_subscriptions[active.context_id] = tuple(subscriptions)
        self._emit_interactive(active, "opened")
        return active

    def _publish_line(self, name: str, snapshot: FluxPickState) -> bool:
        entry = self._state.get_spectrum(name)
        if not entry.aligned or (snapshot.flux_half, snapshot.flux_int) != (
            entry.flux_half,
            entry.flux_int,
        ):
            return self._publication_failures.attempt(
                "align",
                name,
                lambda: self._publish_alignment(
                    name, snapshot.flux_half, snapshot.flux_int
                ),
            )
        return False

    def _sync_published_lines(self, event: SpectrumChangedPayload) -> None:
        if event.name in self._selecting_line_source:
            return  # The selecting command records its own Undo after publication.
        context = self.current_line_pick(event.name)
        if context is None:
            return
        entry = self._state.get_spectrum(event.name)
        snapshot = context.session.snapshot()
        if not entry.aligned or (snapshot.flux_half, snapshot.flux_int) == (
            entry.flux_half,
            entry.flux_int,
        ):
            return
        context.session.commit(
            lambda state: replace(
                state, flux_half=entry.flux_half, flux_int=entry.flux_int
            ),
            record_undo=False,
        )
        if self.current_line_pick(event.name) is context:
            context.session.clear_undo()

    def _updated(self, active: ActiveInteractiveContext) -> None:
        current = (
            self._selection_context
            if active.spectrum_name is None
            else self._contexts.get((active.spectrum_name, active.kind))
        )
        if current is active:
            self._emit_interactive(active, "updated")

    def _emit_interactive(
        self,
        active: ActiveInteractiveContext,
        phase: Literal["opened", "updated", "closed"],
    ) -> None:
        self._bus.emit(
            InteractiveChangedPayload(
                context_id=active.context_id,
                kind=active.kind,
                spectrum_name=active.spectrum_name,
                phase=phase,
            )
        )

    def _on_active_changed(self, _event: ActiveSpectrumChangedPayload) -> None:
        # Only the displayed picker changes; all context identities remain live.
        self._view_selection = False

    def _on_spectrum_removed(self, event: SpectrumRemovedPayload) -> None:
        self._twotone_inputs.pop(event.name, None)
        self._selection_backgrounds.pop(event.name, None)
        self._publication_failures.forget_spectrum(event.name)
        for kind in ("line", "onetone", "twotone"):
            self._retire_spectrum_context(event.name, kind)
        self._forget_selection_region(event.name)

    def _forget_selection_region(self, name: str) -> None:
        context = self.current_cross_selection()
        if context is None or name not in context.session.snapshot().regions:
            return

        def drop_name(state: CrossSelectionState) -> CrossSelectionState:
            regions = {
                key: value for key, value in state.regions.items() if key != name
            }
            change = state.last_change
            if change is not None:
                before = {
                    key: value for key, value in change.regions.items() if key != name
                }
                change = replace(change, regions=before)
            return replace(state, regions=regions, last_change=change)

        context.session.clear_undo()
        if self.current_cross_selection() is context:
            context.session.commit(drop_name, record_undo=False)

    def begin_line_pick(self, name: str) -> LinePickContext:
        """Reuse a named context or open captured-input device-axis picking.

        On first open without published alignment, seed the lines and publish
        them to State with no source. Reusing a context or opening an already
        aligned spectrum does not publish. OneTone fixes magnitude_only to True.
        InvalidInputError rejects unknown names. FailedPreconditionError rejects
        a disposed owner. RuntimeError rejects off-owner use.
        """
        self._require_owner()
        if self._disposed:
            raise FailedPreconditionError("interactive owner is disposed")
        if name not in self._state.spectrums:
            raise InvalidInputError(f"unknown spectrum {name!r}")
        checkpoint = self._capture_begin_checkpoint()
        current = self.current_line_pick(name)
        self._check_begin_checkpoint(checkpoint)
        if current is not None:
            self._displayed[name] = "line"
            self._view_selection = False
            return current
        entry = self._state.spectrums[name]
        inputs = entry.picker_inputs()
        if entry.aligned:
            half, integer = entry.flux_half, entry.flux_int
        else:
            half, integer = fold_initial_lines(inputs.dev_values, None, None)
        plugin = SharedFluxPickPlugin(
            inputs,
            FluxPickState(
                flux_half=half,
                flux_int=integer,
                magnitude_only=entry.spec_type == "OneTone",
            ),
            build_result=lambda state: analyze_flux_pick(inputs, state),
        )
        if self._background is not None:
            plugin.bind_background(self._background)
        context = LinePickContext(name, plugin, plugin.open(self._owner))
        active = self._install_context(context)
        if (
            not entry.aligned
            and self.current_line_pick(name) is context
            and self._publish_line(name, context.session.snapshot())
        ):
            self._updated(active)
        return context

    def current_line_pick(self, name: str | None = None) -> LinePickContext | None:
        """Read an open line context; omitted name follows the displayed picker."""
        self._require_owner()
        active = (
            self.inspect() if name is None else self._inspect_spectrum(name, "line")
        )
        return (
            active.context
            if active is not None and isinstance(active.context, LinePickContext)
            else None
        )

    def select_alignment_source(self, name: str, source: str | None) -> None:
        """Change the source for an open Align session, even if the lines match.

        Only changed lines are written to the session and recorded for Undo.
        None stops following without changing the lines or Undo. Selecting the
        current source does nothing. On the owner loop, InvalidInputError reports
        an unknown spectrum or ineligible source; FailedPreconditionError reports
        a missing Align session or reentrant selection. Publication errors
        propagate before the session is edited.
        """
        self._require_owner()
        entry = self._state.get_spectrum(name)
        context = self.current_line_pick(name)
        if context is None or name in self._selecting_line_source:
            raise FailedPreconditionError(f"No available Align session for {name!r}")
        if source == entry.alignment_source:
            return
        # Publish directly so the caller receives source selection errors.
        if source is None:
            self._publish_alignment(name, entry.flux_half, entry.flux_int)
        else:
            self._selecting_line_source.add(name)
            try:
                self._link_alignment(name, source)
                if self.current_line_pick(name) is context:
                    published = self._state.get_spectrum(name)
                    lines = (published.flux_half, published.flux_int)
                    snapshot = context.session.snapshot()
                    if lines != (snapshot.flux_half, snapshot.flux_int):
                        context.plugin.actions.set_lines.execute(context.session, lines)
            finally:
                self._selecting_line_source.remove(name)
        if self._publication_failures.clear_failure("align", name):
            active = self._contexts.get((name, "line"))
            if active is not None and active.context is context:
                self._updated(active)

    def begin_sample_pick(self, name: str) -> OneTonePickContext | TwoTonePickContext:
        """Open/reuse sampling for the named spectrum, using its published type.

        Unknown names raise InvalidInputError. A disposed owner raises
        FailedPreconditionError. Neither picker requires alignment. Without a
        published result, OneTone publishes inline and TwoTone starts a job.
        Return its actual OneTone/TwoTone context, retaining the same lifetime,
        replacement and owner-thread rules as the explicit picker entry points.
        """
        self._require_owner()
        entry = self._state.get_spectrum(name)
        if entry.spec_type == "OneTone":
            return self.begin_onetone_pick(name)
        return self.begin_twotone_pick(name)

    def begin_onetone_pick(self, name: str) -> OneTonePickContext:
        """Open OneTone picking from published peaks or detect at the default threshold.

        The first open without a points result publishes peaks and the threshold
        state. Opening with a published result does not write to State. Reopening
        keeps the same session and Undo. Unknown name raises InvalidInputError.
        Wrong type or a disposed owner raises FailedPreconditionError; off-owner
        access raises RuntimeError.
        """
        self._require_owner()
        if self._disposed:
            raise FailedPreconditionError("interactive owner is disposed")
        if name not in self._state.spectrums:
            raise InvalidInputError(f"unknown spectrum {name!r}")
        entry = self._state.spectrums[name]
        if entry.spec_type != "OneTone":
            raise FailedPreconditionError(
                "one-tone picking requires a OneTone spectrum"
            )
        current = self.current_onetone_pick(name)
        if current is not None:
            self._displayed[name] = "onetone"
            self._view_selection = False
            return current
        inputs = OneToneInputs(entry.picker_inputs())
        plugin = OneTonePickPlugin(inputs, page_state=entry.onetone_state)
        context = OneTonePickContext(name, plugin, plugin.open(self._owner))
        active = self._install_context(context)
        if (
            not entry.points_completed
            and entry.onetone_state is None
            and self.current_onetone_pick(name) is context
            and self._publish_onetone(context)
        ):
            self._updated(active)
        return context

    def current_onetone_pick(
        self, name: str | None = None
    ) -> OneTonePickContext | None:
        """Read an open OneTone context; omitted name follows the displayed picker."""
        self._require_owner()
        active = (
            self.inspect() if name is None else self._inspect_spectrum(name, "onetone")
        )
        return (
            active.context
            if active is not None and isinstance(active.context, OneTonePickContext)
            else None
        )

    def _publish_onetone(self, context: OneTonePickContext) -> bool:
        snapshot = context.session.snapshot()
        result = analyze_onetone_pick(context.plugin.inputs, snapshot)
        name = context.spectrum_name
        return self._publication_failures.attempt(
            "sample",
            name,
            lambda: self._publish_points(
                name, result.dev_values, result.freqs, snapshot
            ),
        )

    def begin_twotone_pick(self, name: str) -> TwoTonePickContext:
        """Reuse a named TwoTone context or open native point picking.

        Unknown name raises InvalidInputError. Wrong type or a disposed owner
        raises FailedPreconditionError. On first open without a result, launch
        background publication. Reopening retains the same session and Undo.
        Off-owner use raises RuntimeError; invalid raw data raises ValueError.
        """
        self._require_owner()
        if self._disposed:
            raise FailedPreconditionError("interactive owner is disposed")
        if name not in self._state.spectrums:
            raise InvalidInputError(f"unknown spectrum {name!r}")
        entry = self._state.spectrums[name]
        if entry.spec_type != "TwoTone":
            raise FailedPreconditionError(
                "two-tone picking requires a TwoTone spectrum"
            )
        checkpoint = self._capture_begin_checkpoint()
        current = self.current_twotone_pick(name)
        self._check_begin_checkpoint(checkpoint)
        if current is not None:
            self._displayed[name] = "twotone"
            self._view_selection = False
            return current
        inputs = self._twotone_inputs.get(name)
        if inputs is None:
            inputs = TwoToneInputs(entry.picker_inputs())
            self._twotone_inputs[name] = inputs
        plugin = TwoTonePickPlugin(inputs, page_state=entry.twotone_state)
        if self._background is not None:
            plugin.bind_background(self._background)
        context = TwoTonePickContext(name, plugin, plugin.open(self._owner))
        self._install_context(context)
        if (
            not entry.points_completed
            and entry.twotone_state is None
            and self.current_twotone_pick(name) is context
        ):
            self._publish_twotone(context)
        return context

    def current_twotone_pick(
        self, name: str | None = None
    ) -> TwoTonePickContext | None:
        """Read an open TwoTone context; omitted name follows the displayed picker."""
        self._require_owner()
        active = (
            self.inspect() if name is None else self._inspect_spectrum(name, "twotone")
        )
        return (
            active.context
            if active is not None and isinstance(active.context, TwoTonePickContext)
            else None
        )

    def page_status(
        self, name: str | None, *, page: publication_status.PageName = "sample"
    ) -> publication_status.PageStatus:
        """Read Align or Sample status for a named spectrum, or global Filter status.

        Pass None for Filter. A page with no failed write or current TwoTone job
        is idle. Read on the owner loop.
        """
        self._require_owner()
        if page == "filter":
            name = None
        if page == "sample" and name is not None:
            job = self._twotone_jobs.get(name)
            if job is not None:
                return job.status
        return self._publication_failures.read(page, name)

    def computing(self) -> bool:
        """Report whether any spectrum awaits its latest J3 calculation."""
        self._require_owner()
        return any(job.status.computing for job in self._twotone_jobs.values())

    def _publish_twotone(self, context: TwoTonePickContext) -> None:
        name = context.spectrum_name
        active = self._contexts[(name, "twotone")]
        snapshot = context.session.snapshot()
        entry = self._state.get_spectrum(name)
        published = entry.twotone_state
        if published is None and entry.points_completed:
            # A restored checkpoint has points but does not store picker state.
            published = context.plugin.seed
        matches_published = published is not None and _same_point_inputs(
            snapshot, published
        )
        job = self._twotone_jobs.get(name)
        if not matches_published and (
            job is None or not _same_point_inputs(job.state, snapshot)
        ):
            self._start_twotone(active, context, snapshot)
            return

        # A matching calculation keeps its point inputs. Only the tools can
        # change here; a restored result may not have tool settings yet.
        try:
            if entry.twotone_state is not None and published is not None and (snapshot.width, snapshot.mode) != (
                published.width,
                published.mode,
            ):
                self._publish_page_state(
                    name, replace(published, width=snapshot.width, mode=snapshot.mode)
                )
        except Exception as exc:
            logger.exception("TwoTone brush publication failed for %s", name)
            self._twotone_failed(active, snapshot, exc)
            return
        if matches_published and self._twotone_jobs.pop(name, None) is not None:
            self._updated(active)

    def _start_twotone(
        self,
        active: ActiveInteractiveContext,
        context: TwoTonePickContext,
        snapshot: TwoTonePickState,
    ) -> None:
        name = context.spectrum_name
        status = replace(self.page_status(name), computing=True)
        job = _TwoToneJob(snapshot, status)
        self._twotone_jobs[name] = job
        self._updated(active)
        if self._twotone_jobs.get(name) is not job:
            return

        def failed(exc: BackgroundError) -> None:
            self._require_owner()
            if self._twotone_jobs.get(name) is job:
                self._twotone_failed(active, snapshot, exc)

        def done(result: object) -> None:
            self._require_owner()
            if self._twotone_jobs.get(name) is not job:
                return
            try:
                if not isinstance(result, TwoTonePickResult):
                    raise TypeError("TwoTone background returned an invalid result")
                # Any tool-only commits retain these point inputs.
                latest = context.session.snapshot()
                self._publish_points(name, result.dev_values, result.freqs, latest)
            except Exception as exc:
                logger.exception("TwoTone point publication failed for %s", name)
                failed(exc)
                return
            if self._twotone_jobs.get(name) is job:
                self._twotone_jobs.pop(name)
                self._updated(active)

        build = context.plugin.build_result
        try:
            context.plugin.run_background(lambda: build(snapshot), done, failed)
        except Exception as exc:
            logger.exception("TwoTone background submission failed for %s", name)
            failed(exc)

    def _twotone_failed(
        self,
        active: ActiveInteractiveContext,
        snapshot: TwoTonePickState,
        exc: BackgroundError,
    ) -> None:
        name = active.spectrum_name
        if name is None:
            raise RuntimeError("TwoTone publication requires a spectrum")
        self._twotone_jobs[name] = _TwoToneJob(
            snapshot, publication_status.PageStatus.failed(exc)
        )
        self._updated(active)

    def begin_cross_selection(self) -> CrossSelectionContext:
        """Open the live Filter and publish full masks for spectra missing one.

        Only spectra with points need masks. If all such spectra already have a
        mask, opening does not write to State. Reuse the same session and Undo,
        or seed from published masks and distance.
        A disposed owner, an empty cloud or unaligned points raise
        FailedPreconditionError. Invalid grids raise ValueError; off-owner calls
        raise RuntimeError.
        """
        self._require_owner()
        if self._disposed:
            raise FailedPreconditionError("interactive owner is disposed")
        checkpoint = self._capture_begin_checkpoint()
        if not self._cross_selection_inputs().spectrums:
            raise FailedPreconditionError(
                "cross-selection requires a usable point cloud"
            )
        self._check_begin_checkpoint(checkpoint)
        current = self.current_cross_selection()
        if current is None:
            plugin = CrossSelectionPlugin(
                self._cross_selection_inputs,
                regions={
                    name: entry.region_mask
                    for name, entry in self._state.spectrums.items()
                    if entry.region_mask is not None
                },
                min_distance=self._state.selection.min_distance,
            )
            self._check_begin_checkpoint(checkpoint)
            current = CrossSelectionContext(
                plugin=plugin,
                session=plugin.open(self._owner),
                read_inputs=self._read_selection_display,
            )
            self._install_context(current)
        self._view_selection = True
        if self.current_cross_selection() is current:
            missing = {
                name: np.ones(entry.raw["signals"].shape, dtype=np.bool_)
                for name, entry in self._state.spectrums.items()
                if entry.point_count and entry.region_mask is None
            }
            active = self._selection_context
            if (
                missing
                and active is not None
                and self._publication_failures.attempt(
                    "filter",
                    None,
                    lambda: self._publish_selection(
                        missing, self._state.selection.min_distance
                    ),
                )
            ):
                self._updated(active)
        return current

    def _read_selection_display(self) -> CrossSelectionInputs:
        inputs = self._cross_selection_inputs()
        return replace(
            inputs,
            backgrounds=tuple(self._selection_background(s) for s in inputs.spectrums),
        )

    def _selection_background(
        self, spectrum: CrossSelectionSpectrum
    ) -> CrossSelectionBackground:
        entry = self._state.get_spectrum(spectrum.name)
        fluxs, signals = entry.raw["fluxs"], entry.raw["signals"]
        cached = self._selection_backgrounds.get(entry.name)
        if (
            cached is not None
            and cached.raw_fluxs is fluxs
            and cached.raw_signals is signals
        ):
            return cached.background
        grid = entry.session_grid
        use_phase = entry.spec_type == "TwoTone"
        if grid is not None and not grid.complete.all():
            values = np.full(signals.shape, np.nan, dtype=np.float64)
            if grid.complete.any():
                values[grid.complete] = cast2real_and_norm(signals[grid.complete], use_phase=use_phase)
        else:
            values = cast2real_and_norm(signals, use_phase=use_phase)
        background = CrossSelectionBackground(
            entry.name, spectrum.grid_fluxs(), spectrum.freqs, values,
        )
        self._selection_backgrounds[entry.name] = _SelectionBackground(
            fluxs, signals, background
        )
        return background

    def current_cross_selection(self) -> CrossSelectionContext | None:
        """Read the live Filter context without opening it or changing Undo."""
        self._require_owner()
        active = self._selection_context
        context = active.context if active is not None else None
        return context if isinstance(context, CrossSelectionContext) else None

    def _publish_filter(self, state: CrossSelectionState) -> None:
        regions: dict[str, NDArray[np.bool_]] = {}
        for name, entry in self._state.spectrums.items():
            region = state.regions.get(name)
            published = entry.region_mask
            if region is None:
                if published is None or published.all():
                    continue
                # An absent session region means all selected, including after Undo.
                region = np.ones(published.shape, dtype=np.bool_)
            if published is None or not np.array_equal(published, region):
                regions[name] = region
        if regions or state.min_distance != self._state.selection.min_distance:
            self._publication_failures.attempt(
                "filter",
                None,
                lambda: self._publish_selection(regions, state.min_distance),
            )

    def _retire_spectrum_context(self, name: str, kind: InteractiveKind) -> None:
        if kind == "twotone":
            self._twotone_jobs.pop(name, None)
        active = self._contexts.pop((name, kind), None)
        if active is not None:
            if self._displayed.get(name) == kind:
                self._displayed.pop(name, None)
            self._retire(active)

    def _retire(self, active: ActiveInteractiveContext, *, notify: bool = True) -> None:
        active.context.session.close_input()
        for unsubscribe in self._context_subscriptions.pop(active.context_id, ()):
            unsubscribe()
        if notify:
            self._emit_interactive(active, "closed")

    def reset_session(self) -> None:
        """Retire all old work without per-picker events, on the owner loop.

        The Controller emits one SessionOpened fact after all owners reset.
        An old completion can no longer match a current TwoTone job.
        """
        self._require_owner()
        self._twotone_jobs.clear()
        for active in self._contexts.values():
            self._retire(active, notify=False)
        if self._selection_context is not None:
            self._retire(self._selection_context, notify=False)
        self._contexts.clear()
        self._displayed.clear()
        self._selection_context = None
        self._view_selection = False
        self._selection_backgrounds.clear()
        self._twotone_inputs.clear()
        self._publication_failures.clear()

    def dispose(self) -> None:
        """Reject admission before retiring input, then release subscriptions.

        Idempotent owner-loop call. Synchronous closed callbacks cannot begin new
        input. EventBus logs and isolates ordinary callback exceptions. Source
        subscriptions are released even when retirement raises.
        """
        self._require_owner()
        if self._disposed:
            return
        self._disposed = True
        try:
            for name, kind in tuple(self._contexts):
                self._retire_spectrum_context(name, kind)
            active = self._selection_context
            self._selection_context = None
            self._view_selection = False
            if active is not None:
                self._retire(active)
        finally:
            self._twotone_inputs.clear()
            self._publication_failures.clear()
            for unsubscribe in self._subscriptions:
                unsubscribe()
            self._subscriptions = ()
