"""Fluxdep-owned interactive contexts, independent of Qt presentation."""

from __future__ import annotations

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
    FluxPickInputs,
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
from zcu_tools.gui.app.fluxdep.cross_selection import CrossSelectionPlugin
from zcu_tools.gui.app.fluxdep.event_bus import (
    ActiveSpectrumChangedPayload,
    EventBus,
    InteractiveChangedPayload,
    InteractiveKind,
    SpectrumAddedPayload,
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
from zcu_tools.gui.session.ports import OwnerScheduler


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
class PublicationReceipt[T]:
    """The accepted TwoTone result and downstream invalidations from Finish.

    result is detached from State. invalidated lists the labels captured before
    Controller emitted the publication fact. Publication failures raise.
    """

    result: T
    invalidated: list[str]


@dataclass(frozen=True, slots=True)
class FluxDepInteractivePorts:
    """Runtime collaborators for app-owned picking and joint-cloud selection.

    background delivers computation on the owner loop; None rejects auto-align.
    publish_alignment receives spectrum name and native device half/integer lines.
    link_alignment receives target name and the independent spectrum it will follow.
    publish_points receives name, native device/GHz arrays and the page snapshot.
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
    cross_selection_inputs: Callable[[], CrossSelectionInputs]
    publish_selection: Callable[[Mapping[str, NDArray[np.bool_]], float], list[str]]


class FluxDepInteractiveOwner:
    """Own live Align and Sample contexts per spectrum and one global Filter.

    Align, OneTone and Filter publish edits without closing their sessions.
    Their selections and Undo survive presentation changes and other publications.
    TwoTone still publishes through Finish and retires on a spectrum change or
    a switch to Align. Removing a spectrum retires its contexts; dispose closes all.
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
            bus.subscribe(SpectrumAddedPayload, self._on_spectrum_changed).unsubscribe,
            bus.subscribe(
                SpectrumRemovedPayload, self._on_spectrum_changed
            ).unsubscribe,
            bus.subscribe(
                SpectrumChangedPayload, self._sync_published_lines
            ).unsubscribe,
            bus.subscribe(
                SpectrumChangedPayload, self._on_spectrum_changed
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

    def _install_context(self, context: InteractiveContext) -> None:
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
            subscriptions = [context.session.subscribe(lambda: self._updated(active))]
        self._context_subscriptions[active.context_id] = tuple(subscriptions)
        self._emit_interactive(active, "opened")

    def _publish_line(self, name: str, snapshot: FluxPickState) -> None:
        entry = self._state.get_spectrum(name)
        if not entry.aligned or (snapshot.flux_half, snapshot.flux_int) != (
            entry.flux_half,
            entry.flux_int,
        ):
            self._publish_alignment(entry.name, snapshot.flux_half, snapshot.flux_int)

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
        # Only the displayed picker changes; all draft identities remain live.
        self._view_selection = False

    def _on_spectrum_changed(
        self,
        event: SpectrumAddedPayload | SpectrumRemovedPayload | SpectrumChangedPayload,
    ) -> None:
        if isinstance(event, SpectrumRemovedPayload):
            self._twotone_inputs.pop(event.name, None)
            self._selection_backgrounds.pop(event.name, None)
            for kind in ("line", "onetone", "twotone"):
                self._retire_spectrum_context(event.name, kind)
            self._forget_selection_region(event.name)
        else:
            self._retire_spectrum_context(event.name, "twotone")

    def _forget_selection_region(self, name: str) -> None:
        context = self.current_cross_selection()
        if context is None:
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
        a disposed owner. Reentrant retirement that changes
        context or spectrum/selection publications, or disposes the
        owner raises FailedPreconditionError and keeps the callback's result.
        RuntimeError rejects off-owner use.
        """
        self._require_owner()
        if self._disposed:
            raise FailedPreconditionError("interactive owner is disposed")
        if name not in self._state.spectrums:
            raise InvalidInputError(f"unknown spectrum {name!r}")
        checkpoint = self._capture_begin_checkpoint()
        current = self.current_line_pick(name)
        self._check_begin_checkpoint(checkpoint)
        self._retire_spectrum_context(name, "twotone")
        self._check_begin_checkpoint(checkpoint)
        if current is not None:
            self._displayed[name] = "line"
            self._view_selection = False
            return current
        entry = self._state.spectrums[name]
        inputs = FluxPickInputs(
            entry.raw["signals"], entry.raw["dev_values"], entry.raw["freqs"]
        )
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
        self._install_context(context)
        if not entry.aligned and self.current_line_pick(name) is context:
            self._publish_line(name, context.session.snapshot())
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
        if source is None:
            self._publish_alignment(name, entry.flux_half, entry.flux_int)
            return

        # Publish directly, not from Session's exception-isolating subscriber.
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

    def begin_sample_pick(self, name: str) -> OneTonePickContext | TwoTonePickContext:
        """Open/reuse sampling for the named spectrum, using its published type.

        Unknown names raise InvalidInputError. A disposed owner raises
        FailedPreconditionError. Neither picker requires alignment. Only OneTone
        writes to State on open, and only if no points result has been published.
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
        inputs = OneToneInputs(
            FluxPickInputs(
                entry.raw["signals"], entry.raw["dev_values"], entry.raw["freqs"]
            )
        )
        plugin = OneTonePickPlugin(inputs, page_state=entry.onetone_state)
        context = OneTonePickContext(name, plugin, plugin.open(self._owner))
        self._install_context(context)
        if not entry.points_completed and self.current_onetone_pick(name) is context:
            self._publish_onetone(context)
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

    def _publish_onetone(self, context: OneTonePickContext) -> None:
        snapshot = context.session.snapshot()
        result = analyze_onetone_pick(context.plugin.inputs, snapshot)
        self._publish_points(
            context.spectrum_name, result.dev_values, result.freqs, snapshot
        )

    def begin_twotone_pick(self, name: str) -> TwoTonePickContext:
        """Reuse a named TwoTone context or open native point picking.

        Unknown name raises InvalidInputError. Wrong type or a disposed owner
        raises FailedPreconditionError. Opening does not publish to State. The
        draft has its own session and does not close Align input. Off-owner use
        raises RuntimeError; invalid raw data raises ValueError.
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
            inputs = TwoToneInputs(
                FluxPickInputs(
                    entry.raw["signals"], entry.raw["dev_values"], entry.raw["freqs"]
                )
            )
            self._twotone_inputs[name] = inputs
        plugin = TwoTonePickPlugin(inputs)
        context = TwoTonePickContext(name, plugin, plugin.open(self._owner))
        self._install_context(context)
        return context

    def current_twotone_pick(
        self, name: str | None = None
    ) -> TwoTonePickContext | None:
        """Read an open TwoTone draft; omitted name follows the displayed picker."""
        self._require_owner()
        active = (
            self.inspect() if name is None else self._inspect_spectrum(name, "twotone")
        )
        return (
            active.context
            if active is not None and isinstance(active.context, TwoTonePickContext)
            else None
        )

    def finish_twotone_pick(
        self, name: str | None = None
    ) -> PublicationReceipt[TwoTonePickResult]:
        """Compute latest committed points, close input and publish through PointsService.

        name addresses a literal spectrum; omission reads the displayed draft.
        Missing context raises FailedPreconditionError. Validation failure keeps
        context editable. Clear context before publication; publication failure
        remains terminal. Return a PublicationReceipt with the accepted numeric
        result and Controller's pre-emit invalidated labels. Never use a widget's
        pending or cached preview.
        """
        self._require_owner()
        context = self.current_twotone_pick(name)
        if context is None:
            raise FailedPreconditionError("no active two-tone picker")
        snapshot = context.session.snapshot()
        context.plugin.can_finish(snapshot)
        try:
            result = context.plugin.finish(context.session)
        finally:
            self._retire_spectrum_context(context.spectrum_name, "twotone")
        invalidated = self._publish_points(
            context.spectrum_name, result.dev_values, result.freqs, snapshot
        )
        return PublicationReceipt(result, invalidated)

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
            if missing:
                self._publish_selection(missing, self._state.selection.min_distance)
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
        background = CrossSelectionBackground(
            entry.name,
            spectrum.grid_fluxs(),
            spectrum.freqs,
            cast2real_and_norm(signals, use_phase=entry.spec_type == "TwoTone"),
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
            self._publish_selection(regions, state.min_distance)

    def _retire_spectrum_context(self, name: str, kind: InteractiveKind) -> None:
        active = self._contexts.pop((name, kind), None)
        if active is not None:
            if self._displayed.get(name) == kind:
                self._displayed.pop(name, None)
            self._retire(active)

    def _retire(self, active: ActiveInteractiveContext) -> None:
        active.context.session.close_input()
        for unsubscribe in self._context_subscriptions.pop(active.context_id, ()):
            unsubscribe()
        self._emit_interactive(active, "closed")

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
            for unsubscribe in self._subscriptions:
                unsubscribe()
            self._subscriptions = ()
