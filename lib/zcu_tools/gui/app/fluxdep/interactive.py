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
    CrossSelectionResult,
    CrossSelectionSpectrum,
    CrossSelectionState,
    analyze_cross_selection,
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
    OneTonePickResult,
    OneTonePickState,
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
    SelectionChangedPayload,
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


@dataclass(slots=True)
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
    # Published source captured at begin; draft edits never mutate this source.
    inherited_from: str | None = None
    # A line move or auto-align start makes this draft independently aligned.
    alignment_changed: bool = False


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


@dataclass(slots=True)
class CrossSelectionContext:
    """Live global Filter, without a captured point cloud or source versions.

    plugin owns the editing Actions. session holds draft regions, distance
    and tool, with single-level Undo. read_inputs queries the current points,
    alignment and plot backgrounds on the owner loop. selection_version
    tracks publication while this Apply/Finish draft is open. Detached views
    do not close the session.
    """

    plugin: CrossSelectionPlugin
    session: Session[CrossSelectionState]
    read_inputs: Callable[[], CrossSelectionInputs]
    selection_version: int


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
    """One successful app publication, independent of subsequent owner changes.

    result is the accepted kernel numeric result for this command; its arrays
    remain detached from State. invalidated lists downstream labels captured by
    Controller before emitting the publication fact. Four terminal picker kinds
    share this atomic correspondence. Failures raise instead of returning a
    receipt; line/sample failures after retirement do not reopen input.
    """

    result: T
    invalidated: list[str]


@dataclass(frozen=True, slots=True)
class FluxDepInteractivePorts:
    """Runtime collaborators for app-owned picking and joint-cloud selection.

    background delivers computation on the owner loop; None rejects auto-align.
    publish_alignment receives spectrum name, native device half/integer lines,
    and the current inherited source (None for an edited or auto-aligned draft).
    publish_points receives name and native device/GHz arrays; PointsService owns
    native coordinate sorting. cross_selection_inputs queries the current grids,
    points and bounds, without plot backgrounds. publish_selection receives
    raw-grid masks by name and the normalized distance; Controller owns its
    single version bump and event. Publication errors propagate without rollback.
    """

    background: BackgroundSubmitter | None
    publish_alignment: Callable[[str, float, float, str | None], list[str]]
    publish_points: Callable[[str, NDArray[np.float64], NDArray[np.float64]], list[str]]
    cross_selection_inputs: Callable[[], CrossSelectionInputs]
    publish_selection: Callable[[Mapping[str, NDArray[np.bool_]], float], list[str]]


class FluxDepInteractiveOwner:
    """Own one picker per spectrum and one global Filter on the owner loop.

    Views and active display may change without retiring drafts. Replacing a
    spectrum's picker kind closes only that spectrum's old input. Source
    publications retire affected spectrum pickers, not the live Filter. Each
    line plugin has its own single-flight worker; late closed-input delivery
    cannot publish. dispose retires every draft and releases subscriptions.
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
        self._publish_points = ports.publish_points
        self._cross_selection_inputs = ports.cross_selection_inputs
        self._publish_selection = ports.publish_selection
        self._contexts: dict[str, ActiveInteractiveContext] = {}
        self._twotone_inputs: dict[str, TwoToneInputs] = {}
        self._selection_context: ActiveInteractiveContext | None = None
        self._view_selection = False
        self._selection_backgrounds: dict[str, _SelectionBackground] = {}
        self._next_context_id = 1
        self._context_subscriptions: dict[int, tuple[Callable[[], None], ...]] = {}
        self._disposed = False
        self._publishing_selection = False
        self._subscriptions: tuple[Callable[[], None], ...] = (
            bus.subscribe(
                ActiveSpectrumChangedPayload, self._on_active_changed
            ).unsubscribe,
            bus.subscribe(SpectrumAddedPayload, self._on_spectrum_changed).unsubscribe,
            bus.subscribe(
                SelectionChangedPayload, self._on_selection_changed
            ).unsubscribe,
            bus.subscribe(
                SpectrumRemovedPayload, self._on_spectrum_changed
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

        Return None when absent, closed or source-invalidated. Invalid input is
        retired; valid reads do not open input, consume Undo or change display.
        Owner-loop access is required; off-owner calls raise RuntimeError.
        """
        self._require_owner()
        return (
            self._selection_context
            if self.current_cross_selection() is not None
            else None
        )

    def inspect(self, name: str | None = None) -> ActiveInteractiveContext | None:
        """Read a literal named draft, or the displayed draft when name is None.

        Every string, including "selection", addresses only that spectrum.
        inspect_selection reads global Filter regardless of display. Unknown
        names and absent drafts return None, without opening a Session.
        Invalidated or closed input is retired; valid reads do not change input,
        display, Undo or publication. Off-owner access raises RuntimeError.
        """
        self._require_owner()
        if name is None and self._view_selection:
            return self.inspect_selection()
        key = self._state.active_spectrum if name is None else name
        active = self._contexts.get(key) if key is not None else None
        if active is None:
            return None
        context = active.context
        if isinstance(context, CrossSelectionContext):
            raise RuntimeError("global Filter stored as a spectrum draft")
        if context.spectrum_name not in self._state.spectrums:
            self.cancel(context.spectrum_name)
            return None
        if isinstance(context, TwoTonePickContext):
            entry = self._state.spectrums[context.spectrum_name]
            if entry.spec_type != "TwoTone":
                self.cancel(context.spectrum_name)
                return None
        try:
            context.session.ensure_input_open()
        except FailedPreconditionError:
            self.cancel(context.spectrum_name)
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

    def _cancel_for_begin(self, checkpoint: _BeginCheckpoint, name: str | None) -> None:
        """Retire the literal spectrum or global Filter, then check admission."""
        if name is None:
            self.cancel_selection()
        else:
            self.cancel(name)
        self._check_begin_checkpoint(checkpoint)

    def _install_context(self, context: InteractiveContext) -> None:
        active = ActiveInteractiveContext(self._next_context_id, context)
        self._next_context_id += 1
        if isinstance(context, CrossSelectionContext):
            self._selection_context = active
        else:
            self._contexts[context.spectrum_name] = active
        self._view_selection = isinstance(context, CrossSelectionContext)
        if isinstance(context, LinePickContext):
            initial = context.session.snapshot()
            previous_lines = (initial.flux_half, initial.flux_int)

            def line_updated() -> None:
                nonlocal previous_lines
                state = context.session.snapshot()
                lines = (state.flux_half, state.flux_int)
                # Session notifications also include no-ops and presentation flags.
                if lines != previous_lines:
                    context.alignment_changed = True
                previous_lines = lines
                self._updated(active)

            subscriptions = [
                context.session.subscribe(line_updated),
                context.plugin.subscribe_alignment(
                    lambda busy, _error: self._alignment_updated(active, busy=busy)
                ),
            ]
        else:
            subscriptions = [context.session.subscribe(lambda: self._updated(active))]
        self._context_subscriptions[active.context_id] = tuple(subscriptions)
        self._emit_interactive(active, "opened")

    def _alignment_updated(
        self, active: ActiveInteractiveContext, *, busy: bool
    ) -> None:
        if isinstance(active.context, LinePickContext) and busy:
            active.context.alignment_changed = True
        self._updated(active)

    def _updated(self, active: ActiveInteractiveContext) -> None:
        current = (
            self._selection_context
            if active.spectrum_name is None
            else self._contexts.get(active.spectrum_name)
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
            self._forget_selection_region(event.name)
        self.cancel(event.name)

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

    def _on_selection_changed(self, _event: SelectionChangedPayload) -> None:
        active = self._selection_context
        if active is not None and isinstance(active.context, CrossSelectionContext):
            if self._publishing_selection:
                active.context.selection_version = self._state.version.get(
                    SELECTION_VERSION_KEY
                )
            else:
                self.cancel_selection()

    def begin_line_pick(self, name: str) -> LinePickContext:
        """Reuse a named context or open captured-input device-axis picking.

        InvalidInputError rejects unknown names. FailedPreconditionError rejects
        a disposed owner. Seed inherits meaningful alignment;
        OneTone fixes magnitude_only to True. Reentrant retirement that changes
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
        if current is not None:
            return current
        self._cancel_for_begin(checkpoint, name)
        entry = self._state.spectrums[name]
        inputs = FluxPickInputs(
            entry.raw["signals"], entry.raw["dev_values"], entry.raw["freqs"]
        )
        seeded = entry.alignment_seeded or entry.aligned
        half, integer = fold_initial_lines(
            inputs.dev_values,
            entry.flux_half if seeded else None,
            entry.flux_int if seeded else None,
        )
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
        context = LinePickContext(
            name, plugin, plugin.open(self._owner), inherited_from=entry.inherited_from
        )
        self._install_context(context)
        return context

    def current_line_pick(self, name: str | None = None) -> LinePickContext | None:
        """Read a named valid line draft; omitted name follows GUI display."""
        active = self.inspect(name)
        return (
            active.context
            if active is not None and isinstance(active.context, LinePickContext)
            else None
        )

    def finish_line_pick(
        self, name: str | None = None
    ) -> PublicationReceipt[FluxPickAnalysis]:
        """Validate, close and publish alignment; return its publication receipt.

        name addresses a literal spectrum; omission reads the displayed draft.
        Missing context or invalid separation raises FailedPreconditionError;
        validation failure keeps input editable. Clear context before publication.
        Return accepted numeric result and Controller's pre-emit invalidated
        labels in a PublicationReceipt. Publication errors propagate and do not
        reopen terminal input.
        """
        self._require_owner()
        context = self.current_line_pick(name)
        if context is None:
            raise FailedPreconditionError("no active line picker")
        # Validate while editable; retire before publication, even if result building fails.
        context.plugin.can_finish(context.session.snapshot())
        try:
            result = context.plugin.finish(context.session)
        finally:
            self.cancel(context.spectrum_name)
        invalidated = self._publish_alignment(
            context.spectrum_name,
            result.flux_half,
            result.flux_int,
            None if context.alignment_changed else context.inherited_from,
        )
        return PublicationReceipt(result, invalidated)

    def begin_sample_pick(self, name: str) -> OneTonePickContext | TwoTonePickContext:
        """Open/reuse sampling for the named spectrum, using its published type.

        Unknown names raise InvalidInputError. A disposed owner raises
        FailedPreconditionError. Neither picker requires alignment.
        Return its actual OneTone/TwoTone context, retaining the same lifetime,
        replacement and owner-thread rules as the explicit picker entry points.
        """
        self._require_owner()
        entry = self._state.get_spectrum(name)
        if entry.spec_type == "OneTone":
            return self.begin_onetone_pick(name)
        return self.begin_twotone_pick(name)

    def begin_onetone_pick(self, name: str) -> OneTonePickContext:
        """Reuse a named context or open native point picking for a OneTone.

        Unknown name raises InvalidInputError. Wrong type or a disposed owner
        raises FailedPreconditionError. Switching picker kind
        closes old input before replacement. Reentrant retirement that changes
        context or spectrum/selection publications, or disposes the
        owner raises FailedPreconditionError and keeps the callback's result.
        Off-owner use raises RuntimeError.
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
        checkpoint = self._capture_begin_checkpoint()
        current = self.current_onetone_pick(name)
        self._check_begin_checkpoint(checkpoint)
        if current is not None:
            return current
        self._cancel_for_begin(checkpoint, name)
        inputs = OneToneInputs(
            FluxPickInputs(
                entry.raw["signals"], entry.raw["dev_values"], entry.raw["freqs"]
            )
        )
        plugin = OneTonePickPlugin(inputs)
        context = OneTonePickContext(name, plugin, plugin.open(self._owner))
        self._install_context(context)
        return context

    def current_onetone_pick(
        self, name: str | None = None
    ) -> OneTonePickContext | None:
        """Read a named valid onetone draft; omitted name follows GUI display."""
        active = self.inspect(name)
        return (
            active.context
            if active is not None and isinstance(active.context, OneTonePickContext)
            else None
        )

    def finish_onetone_pick(
        self, name: str | None = None
    ) -> PublicationReceipt[OneTonePickResult]:
        """Validate committed indices, close input and publish native point arrays.

        name addresses a literal spectrum; omission reads the displayed draft.
        Missing context raises FailedPreconditionError; invalid state retains
        editable input. Clear ownership before Controller's publication.
        Return the accepted numeric result with pre-emit invalidated labels in
        a PublicationReceipt. Publication failure does not reopen terminal input.
        """
        self._require_owner()
        context = self.current_onetone_pick(name)
        if context is None:
            raise FailedPreconditionError("no active one-tone picker")
        context.plugin.can_finish(context.session.snapshot())
        try:
            result = context.plugin.finish(context.session)
        finally:
            self.cancel(context.spectrum_name)
        invalidated = self._publish_points(
            context.spectrum_name, result.dev_values, result.freqs
        )
        return PublicationReceipt(result, invalidated)

    def begin_twotone_pick(self, name: str) -> TwoTonePickContext:
        """Reuse a named TwoTone context or open native point picking.

        Unknown name raises InvalidInputError. Wrong type or a disposed owner
        raises FailedPreconditionError. Kind switch closes old
        input. Reentrant retirement that changes context, spectrum/selection
        publications, or disposes the owner raises
        FailedPreconditionError and keeps the callback's result. Off-owner use
        raises RuntimeError. Invalid raw data raises ValueError.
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
            return current
        self._cancel_for_begin(checkpoint, name)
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
        """Read a named valid twotone draft; omitted name follows GUI display."""
        active = self.inspect(name)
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
        context.plugin.can_finish(context.session.snapshot())
        try:
            result = context.plugin.finish(context.session)
        finally:
            self.cancel(context.spectrum_name)
        invalidated = self._publish_points(
            context.spectrum_name, result.dev_values, result.freqs
        )
        return PublicationReceipt(result, invalidated)

    def begin_cross_selection(self) -> CrossSelectionContext:
        """Reuse an open Filter or seed a draft from published regions and distance.

        Missing masks start all selected. Spectrum drafts remain live. Reject
        disposed owners, no usable points or unaligned points via FailedPreconditionError.
        Invalid grid data raises ValueError. Reentrant retirement that changes the
        owner or its sources fails without replacing the callback's context.
        Off-owner calls raise RuntimeError.
        """
        self._require_owner()
        if self._disposed:
            raise FailedPreconditionError("interactive owner is disposed")
        checkpoint = self._capture_begin_checkpoint()
        current = self.current_cross_selection()
        self._check_begin_checkpoint(checkpoint)
        if current is not None:
            return current
        if not self._cross_selection_inputs().spectrums:
            raise FailedPreconditionError(
                "cross-selection requires a usable point cloud"
            )
        plugin = CrossSelectionPlugin(
            self._cross_selection_inputs,
            regions={
                name: entry.region_mask
                for name, entry in self._state.spectrums.items()
                if entry.region_mask is not None
            },
            min_distance=self._state.selection.min_distance,
        )
        self._cancel_for_begin(checkpoint, None)
        context = CrossSelectionContext(
            plugin=plugin,
            session=plugin.open(self._owner),
            read_inputs=self._read_selection_display,
            selection_version=self._state.version.get(SELECTION_VERSION_KEY),
        )
        self._install_context(context)
        return context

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
        """Return valid open context or None on owner loop, without starting one.

        External Filter publication closes the draft. Point, alignment and
        collection changes do not retire it. Off-owner use raises RuntimeError.
        Reads never consume Undo.
        """
        self._require_owner()
        active = self._selection_context
        context = active.context if active is not None else None
        if not isinstance(context, CrossSelectionContext):
            return None
        if self._disposed or context.selection_version != self._state.version.get(
            SELECTION_VERSION_KEY
        ):
            self.cancel_selection()
            return None
        try:
            context.session.ensure_input_open()
        except FailedPreconditionError:
            self.cancel_selection()
            return None
        return context

    def apply_cross_selection(self) -> CrossSelectionResult:
        """Publish once without closing input; return detached native Filter numbers.

        Missing/invalid input raises FailedPreconditionError. Publication errors
        leave input editable without rollback. Same owner-only rules as finish.
        """
        return self._publish_cross_selection().result

    def _publish_cross_selection(self) -> PublicationReceipt[CrossSelectionResult]:
        """Synchronously publish current regions and distance once, nonterminally.

        Validate current context and analyze its snapshot, never pending preview.
        Missing/invalid context raises FailedPreconditionError. Publish errors
        propagate and input/Undo remain editable; no rollback is claimed.
        Self-produced SelectionChanged updates the captured version rather than
        cancelling this context; external publication invalidates it.
        Release the self-publication guard in finally, also on failure.
        Off-owner use raises RuntimeError.
        """
        self._require_owner()
        context = self.current_cross_selection()
        if context is None:
            raise FailedPreconditionError("no valid cross-selection context")
        active = self._selection_context
        if active is None:
            raise FailedPreconditionError("cross-selection retired")
        snapshot = context.session.snapshot()
        inputs = self._cross_selection_inputs()
        result = analyze_cross_selection(inputs, snapshot)
        regions = dict(snapshot.regions)
        for spectrum in inputs.spectrums:
            if spectrum.name not in regions:
                regions[spectrum.name] = np.ones(
                    (spectrum.dev_values.size, spectrum.freqs.size), dtype=np.bool_
                )
        self._publishing_selection = True
        try:
            invalidated = self._publish_selection(regions, snapshot.min_distance)
        finally:
            # A publisher may commit and then fail; preserve its actual version, not a rollback.
            context.selection_version = self._state.version.get(SELECTION_VERSION_KEY)
            self._publishing_selection = False
        self._updated(active)
        return PublicationReceipt(result, invalidated)

    def finish_cross_selection(self) -> PublicationReceipt[CrossSelectionResult]:
        """Publish the latest regions and retire Filter after successful publication.

        Require a valid global context. Publication failures propagate without
        closing input or claiming rollback. Return a PublicationReceipt with
        detached kept-mask numbers and pre-emit invalidated labels. Off-owner
        use raises RuntimeError.
        """
        self._require_owner()
        context = self.current_cross_selection()
        result = self._publish_cross_selection()
        # Publication facts may retire this identity and open a successor.
        if self.current_cross_selection() is context:
            self.cancel_selection()
        return result

    def cancel_selection(self) -> None:
        """Retire only global Filter, without publication or named draft loss.

        Idempotent owner-loop command. Closed references remain readable but
        reject edits. Off-owner use raises RuntimeError.
        """
        self._require_owner()
        active = self._selection_context
        self._selection_context = None
        if active is not None:
            self._view_selection = False
            self._retire(active)

    def cancel(self, name: str | None = None) -> None:
        """Retire a literal named draft, or the displayed draft when name is None.

        "selection" is a spectrum name, not Filter. cancel_selection explicitly
        cancels Filter. No publication or other draft loss; absent input is a
        no-op. Off-owner use raises RuntimeError.
        """
        self._require_owner()
        if name is None and self._view_selection:
            self.cancel_selection()
            return
        key = self._state.active_spectrum if name is None else name
        active = self._contexts.pop(key, None) if key is not None else None
        if active is not None:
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
            for name in tuple(self._contexts):
                self.cancel(name)
            self.cancel_selection()
        finally:
            self._twotone_inputs.clear()
            for unsubscribe in self._subscriptions:
                unsubscribe()
            self._subscriptions = ()
