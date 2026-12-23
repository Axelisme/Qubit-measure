"""Shared device-axis line picking for measure and fluxdep owners."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Generic, TypedDict, TypeVar

from zcu_tools.analysis.fluxdep.alignment import FluxAlignment, align_spectrum
from zcu_tools.analysis.fluxdep.line_state import (
    FluxPickInputs,
    FluxPickState,
    move_line,
    require_distinct_lines,
)
from zcu_tools.gui.expected_error import FailedPreconditionError, InvalidInputError
from zcu_tools.gui.interactive.plugin import Action, Command, PluginDefinition
from zcu_tools.gui.interactive.session import Session
from zcu_tools.gui.remote.errors import RemoteError
from zcu_tools.gui.remote.param_spec import JsonType, ParamSpec, validate_params
from zcu_tools.gui.session.ports import BackgroundError, OwnerScheduler

R = TypeVar("R")
logger = logging.getLogger(__name__)


class FluxPickInfo(TypedDict):
    """Worker facts separate from the committed line state.

    alignment_busy is true while the alignment worker has not settled.
    alignment_error says why the latest Auto Align failed or left a line in place,
    one reason per line of text. It is None otherwise and after the next commit.
    """

    alignment_busy: bool
    alignment_error: str | None


@dataclass(frozen=True, slots=True)
class FluxPickActions:
    """Actions against the latest committed device-axis state.

    set_lines installs (half, integer) in native device units, rejecting
    nonfinite or coincident positions. conjugate enables translating both lines
    on subsequent moves.
    """

    set_lines: Action[FluxPickState, tuple[float, float]]
    conjugate: Action[FluxPickState, bool]


class SharedFluxPickPlugin(PluginDefinition[FluxPickState, R], Generic[R]):
    """Qt-free actions, command validation and single-flight auto alignment.

    Inputs own read-only arrays. Each instance binds one operation's background
    runner; all command/status access belongs to its Session owner loop.
    Terminal sessions reject input and ignore late alignment publication.
    """

    inputs: FluxPickInputs
    actions: FluxPickActions

    def __init__(
        self,
        inputs: FluxPickInputs,
        seed: FluxPickState,
        *,
        onetone: bool = False,
        build_result: Callable[[FluxPickState], R],
    ) -> None:
        """Capture inputs and seed; validate line separation before terminal build.

        onetone marks a OneTone resonator spectrum, which decides how alignment
        takes the magnitude (see alignment_map).
        build_result converts accepted state to the app result after input closes.
        Its failure leaves input closed. Commands are move_line(role, position)
        without pointer clamping, set_conjugate(enabled), swap_lines() and
        auto_align().
        """
        move_params = (
            ParamSpec("role", JsonType.STRING, enum=("half", "integer")),
            ParamSpec("position", JsonType.NUMBER),
        )
        conjugate_params = (ParamSpec("enabled", JsonType.BOOLEAN),)
        actions = FluxPickActions(
            set_lines=Action(_set_lines), conjugate=Action(_set_conjugate)
        )

        def move_command(
            session: Session[FluxPickState], params: Mapping[str, object]
        ) -> FluxPickState:
            values = _validate_command(move_params, params)
            role = values["role"]
            position = values["position"]
            if role not in ("half", "integer") or not isinstance(position, float):
                raise InvalidInputError(
                    "move_line requires a role and numeric position"
                )
            session.ensure_input_open()
            try:
                candidate = move_line(
                    session.snapshot(),
                    "half" if role == "half" else "integer",
                    position,
                    min_distance=0.0,
                )
            except ValueError as exc:
                raise InvalidInputError(str(exc)) from exc
            return actions.set_lines.execute(
                session, (candidate.flux_half, candidate.flux_int)
            )

        def swap_command(
            session: Session[FluxPickState], _params: Mapping[str, object]
        ) -> FluxPickState:
            session.ensure_input_open()
            state = session.snapshot()
            return actions.set_lines.execute(session, (state.flux_int, state.flux_half))

        def conjugate_command(
            session: Session[FluxPickState], params: Mapping[str, object]
        ) -> FluxPickState:
            enabled = _validate_command(conjugate_params, params)["enabled"]
            if not isinstance(enabled, bool):
                raise InvalidInputError("conjugate requires a boolean")
            return actions.conjugate.execute(session, enabled)

        PluginDefinition.__init__(
            self,
            plugin_id="flux_pick",
            seed=seed,
            commands=(
                Command("move_line", move_params, move_command),
                Command("set_conjugate", conjugate_params, conjugate_command),
                Command("swap_lines", (), swap_command),
                Command[FluxPickState](
                    "auto_align",
                    (),
                    lambda session, _params: self.start_alignment(session),
                ),
            ),
            can_finish=_require_finishable,
            build_result=build_result,
        )
        object.__setattr__(self, "inputs", inputs)
        object.__setattr__(self, "actions", actions)
        object.__setattr__(self, "_onetone", onetone)
        object.__setattr__(self, "_alignment_busy", False)
        object.__setattr__(self, "_alignment_error", None)
        object.__setattr__(self, "_alignment_listeners", {})
        object.__setattr__(self, "_next_listener", 0)

    _onetone: bool
    _alignment_busy: bool
    _alignment_error: str | None
    _alignment_listeners: dict[int, Callable[[bool, str | None], None]]
    _next_listener: int

    def open(self, owner: OwnerScheduler) -> Session[FluxPickState]:
        """Open one session whose commits also clear alignment_error."""
        session = super().open(owner)

        def clear_error() -> None:
            object.__setattr__(self, "_alignment_error", None)

        session.subscribe(clear_error)
        return session

    @property
    def alignment_busy(self) -> bool:
        """Whether this plugin has an unsettled alignment worker."""
        return self._alignment_busy

    def info(self) -> FluxPickInfo:
        """Return alignment_busy and nullable alignment_error, separate from state."""
        return {
            "alignment_busy": self._alignment_busy,
            "alignment_error": self._alignment_error,
        }

    def subscribe_alignment(
        self, callback: Callable[[bool, str | None], None]
    ) -> Callable[[], None]:
        """Observe owner-loop busy/error changes; return idempotent cleanup."""
        key = self._next_listener
        object.__setattr__(self, "_next_listener", key + 1)
        self._alignment_listeners[key] = callback

        def unsubscribe() -> None:
            self._alignment_listeners.pop(key, None)

        return unsubscribe

    def _notify_alignment(self) -> None:
        for callback in tuple(self._alignment_listeners.values()):
            try:
                callback(self._alignment_busy, self._alignment_error)
            except Exception:
                logger.exception("interactive alignment status subscriber failed")

    def start_alignment(self, session: Session[FluxPickState]) -> FluxPickState:
        """Return captured state after starting one worker, without a state commit.

        FailedPreconditionError rejects terminal input, an unbound runner or a
        second worker. Submission errors propagate after clearing busy status.
        Completion moves each aligned line of the latest state on the owner loop,
        in one Undo step; alignment_error explains a line that stayed.
        """
        session.ensure_input_open()
        if self._alignment_busy:
            raise FailedPreconditionError("Auto Align is already running")
        captured = session.snapshot()
        object.__setattr__(self, "_alignment_busy", True)
        object.__setattr__(self, "_alignment_error", None)
        self._notify_alignment()

        def settle(message: str | None = None) -> None:
            object.__setattr__(self, "_alignment_busy", False)
            object.__setattr__(self, "_alignment_error", message)
            self._notify_alignment()

        def fail(error: BackgroundError) -> None:
            logger.warning("interactive alignment failed: %s", error)
            settle(str(error))

        def on_done(value: object) -> None:
            try:
                session.ensure_input_open()
            except FailedPreconditionError:
                settle()
                return
            try:
                if not isinstance(value, FluxAlignment):
                    raise TypeError("alignment worker must return FluxAlignment")
                latest = session.snapshot()
                moved = value.apply_to(latest)
                if moved != latest:
                    self.actions.set_lines.execute(
                        session, (moved.flux_half, moved.flux_int)
                    )
            except Exception as exc:
                logger.exception("interactive alignment delivery failed")
                fail(exc)
            else:
                settle("\n".join(value.failures) or None)

        try:
            self.run_background(
                lambda: self.calculate_alignment(captured), on_done, fail
            )
        except Exception as exc:
            fail(exc)
            raise
        return captured

    def calculate_alignment(self, state: FluxPickState) -> FluxAlignment:
        """Align the captured spectrum near the lines of state, without writes."""
        return align_spectrum(
            self.inputs.signals,
            self.inputs.dev_values,
            state,
            onetone=self._onetone,
            text=self.inputs.position_text,
        )


def _validate_command(
    specs: tuple[ParamSpec, ...], params: Mapping[str, object]
) -> Mapping[str, object]:
    try:
        return validate_params(specs, params)
    except RemoteError as exc:
        raise InvalidInputError(str(exc)) from exc


def _require_finishable(state: FluxPickState) -> None:
    try:
        require_distinct_lines(state.flux_half, state.flux_int)
    except ValueError as exc:
        raise FailedPreconditionError(str(exc)) from exc


def _set_conjugate(state: FluxPickState, enabled: object) -> FluxPickState:
    if not isinstance(enabled, bool):
        raise InvalidInputError("conjugate requires a boolean")
    return replace(state, conjugate=enabled)


def _set_lines(state: FluxPickState, positions: tuple[float, float]) -> FluxPickState:
    half, integer = positions
    try:
        require_distinct_lines(half, integer)
    except ValueError as exc:
        raise InvalidInputError(str(exc)) from exc
    return replace(state, flux_half=half, flux_int=integer)
