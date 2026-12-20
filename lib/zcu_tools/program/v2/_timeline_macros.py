"""Preprocess timeline operations and translate their flag-free cycle plans."""

# tolerated(file-size): Timeline macros share one native preparation and translation order.

import warnings
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from fractions import Fraction

from qick.asm_v2 import (
    AsmInst,
    CondJump,
    Delay,
    Jump,
    Label,
    Macro,
    OpenLoop,
    QickParam,
    QickProgramV2,
    TimedMacro,
    Wait,
    WriteReg,
)

from ._timeline_axis import CycleAxis
from ._timeline_bounds import CycleBounds, FixedLoopIndex, SelectionProvenance
from ._timeline_expression import select_time, time_variables
from ._timeline_guard import PulseGuard as _PulseGuard
from ._timeline_guard import bounds as _bounds
from ._timeline_outputs import (
    TimelineObservedPulse,
    TimelineObservedTrigger,
    TimelinePlacedConfig,
    TimelinePlacedPulse,
    TimelinePlacedTrigger,
)
from ._timeline_repeat import LoopTimelineEnter, LoopTimelineExit
from ._timeline_runtime import (
    DeferredCoverage,
    EventEnd,
    RuntimeEnd,
    RuntimeMath,
    SelectedEventEnd,
    Time,
    align_end,
    ceil_tick,
    held_registers,
    optional_time_bounds,
    source_expression,
    step_time,
)
from ._timeline_selected import TimelineSelectedPulse
from ._timeline_state import (
    PathState,
    RepeatFrame,
    RepeatFrameSnapshot,
    TimelineBook,
)
from .macro.delay import DelayRegAuto
from .macro.readout import ReadoutEmission
from .macro.structure import TIME_READERS, MarkedCloseLoop, MarkedOpenLoop
from .macro.table import TableSelection
from .modules.base import Module
from .modules.util import get_fclk
from .table_param import TableParam, add_unrounded_us, adds_unrounded


class TimelineFork(Macro):
    """Copy one declared end to fresh names at this preprocessing position."""

    def __repr__(self) -> str:
        # QICK eagerly formats macros even when debug logging is disabled.
        return f"{type(self).__name__}()"

    def __init__(self, book: TimelineBook, source: str, targets: tuple[str, ...]):
        self.book = book
        self.source = source
        self.targets = targets

    def preprocess(self, prog) -> None:
        super().preprocess(prog)
        end = self.book.end(self.source)
        if len(set(self.targets)) != len(self.targets) or any(
            name in self.book.ends
            or any(
                name in frame.external
                for frame in [*self.book.repeats, *self.book.loop_timelines]
            )
            for name in self.targets
        ):
            raise ValueError("fork requires new, distinct timeline names")
        self.book.ends.update(dict.fromkeys(self.targets, end))

    def translate(self, prog) -> None:
        pass


class TimelineJoin(Macro):
    """Merge existing ends without emitting instructions or consuming sources."""

    def __repr__(self) -> str:
        # QICK eagerly formats macros even when debug logging is disabled.
        return f"{type(self).__name__}()"

    def __init__(self, book: TimelineBook, sources: tuple[str, ...], into: str):
        self.book = book
        self.sources = sources
        self.into = into

    def preprocess(self, prog) -> None:
        super().preprocess(prog)
        end = self.book.math.join(
            [
                self.book.end(self.into),
                *(self.book.end(source) for source in self.sources),
            ]
        )
        self.book.ends[self.into] = end

    def translate(self, prog) -> None:
        pass


class TimelineRuntimeAdvance(Macro):
    """Guard all ends against the static part of an unknown nonnegative advance."""

    def __repr__(self) -> str:
        # QICK eagerly formats macros even when debug logging is disabled.
        return f"{type(self).__name__}()"

    def __init__(self, book: TimelineBook, source: DelayRegAuto):
        self.book = book
        self.source = source

    def preprocess(self, prog) -> None:
        auto = self.book.channel_maximum(
            prog, gens=self.source.gens, ros=self.source.ros
        )
        self.book.native_only = True
        try:
            self.source.preprocess(prog)
        finally:
            self.book.native_only = False
        static = self.source.get_time_param("auto_t")
        if static is None:
            static = 0.0
        advance = auto if isinstance(auto, RuntimeEnd) else static
        if isinstance(auto, RuntimeEnd):
            self.source.t_regs["auto_t"] = self.book.math.cycles(auto).register
        remaining = [
            self.book.math.floor(end, advance)
            for end in [
                *self.book.ends.values(),
                *(
                    end
                    for frame in [*self.book.repeats, *self.book.loop_timelines]
                    for end in frame.external.values()
                ),
            ]
        ]
        if all(
            not isinstance(end, RuntimeEnd) and _bounds(end)[1] <= 1e-12
            for end in remaining
        ):
            # No tracked end needs bounds for an arbitrary author register.
            # Certified sources, including table init, still require validation.
            self.book.math.source(self.source.time_reg, author=True)
            self.book.decrement(advance)
            return
        runtime = self.book.math.source(self.source.time_reg)
        self.book.decrement(self.book.math.add(runtime, advance))

    def translate(self, prog) -> None:
        self.source.translate(prog)


class TimelineBoundary(Macro):
    """Reset preprocessing state or emit a linked IR timing boundary."""

    def __repr__(self) -> str:
        # QICK eagerly formats macros even when debug logging is disabled.
        return f"{type(self).__name__}()"

    def __init__(self, book: TimelineBook, section: str):
        self.book = book
        self.section = section

    def preprocess(self, prog) -> None:
        super().preprocess(prog)
        if self.section == "reset":
            self.book.ends = {"default": 0.0}
            self.book.table_ends.clear()
            self.book.cycle_axes.clear()
            self.book.source_expressions.clear()
            self.book.shell_wait_bound = None
            self.book.repeats.clear()
            self.book.loop_timelines.clear()
            self.book.case_path.clear()
            self.book.native_only = False
            self.book.reference_guards = 0
            self.book.runtime_gens.clear()
            self.book.runtime_ros.clear()
            self.book.unknown_native_adcs.clear()
            self.book.native_expressions.clear()
            self.book.native_length_sources.clear()
            self.book.pinned.clear()
        elif self.section == "body_end":
            self.book.check_shell_wait(prog)

    def translate(self, prog) -> None:
        if self.section in ("body_start", "body_end"):
            prog.record_meta(
                type="TIMING_BOUNDARY", name=self.section, info={}, regs={}
            )


class TimelineShellWait(Wait):
    """Project only the final WAIT literal, leaving native reference debits alone."""

    def __repr__(self) -> str:
        # QICK eagerly formats macros even when debug logging is disabled.
        return f"{type(self).__name__}()"

    def __init__(self, book: TimelineBook, t: float):
        super().__init__(t=t, auto=True, gens=False, ros=True, no_warn=True)
        self.book = book
        self.offset = t

    def preprocess(self, prog) -> None:
        bound = self.book.shell_wait_bound
        self.auto = bound is None
        self.t = self.offset if bound is None else self.offset + bound / get_fclk(prog)
        super().preprocess(prog)


class TimelineAdvance(TimedMacro):
    def __repr__(self) -> str:
        # QICK eagerly formats macros even when debug logging is disabled.
        return f"{type(self).__name__}()"

    def __init__(
        self, book, timeline, duration, *, tag=None, aligned=False, range_hint=None
    ):
        super().__init__(tag=tag)
        self.book = book
        self.timeline = timeline
        self.duration = duration
        self.range_hint = range_hint
        self.aligned = aligned
        self.event_ends: tuple[EventEnd | SelectedEventEnd, ...] = ()

    def preprocess(self, prog) -> None:
        if isinstance(self.duration, str):
            duration = self.book.math.snapshot(
                self.book.math.source(self.duration, self.range_hint, author=True)
            )
        else:
            duration = (
                step_time(prog, self.duration)
                if self.aligned
                or isinstance(self.duration, QickParam)
                and not isinstance(self.duration, TableParam)
                else self.duration
            )
        previous = self.book.end(self.timeline)
        events = self._events(previous)
        # max(ceil(Ei+post)) equals ceil(max(Ei)+post).
        end = self.book.math.join(
            [0.0, *(self._finish(prog, event, duration) for event in events)]
        )
        self.book.set_end(self.timeline, end)
        self.resolved_time = end

    def _events(self, previous: Time) -> list[EventEnd | SelectedEventEnd]:
        """Keep the raw fractional maximum envelope before adding any post."""
        events: list[EventEnd | SelectedEventEnd] = []
        # A selected event already pairs the chosen waveform with its post.
        # An unposted origin is not another child, including for negative posts.
        if not any(isinstance(event, SelectedEventEnd) for event in self.event_ends):
            events.append(EventEnd(previous, 0.0))
        for event in self.event_ends:
            for index, candidate in enumerate(events):
                if isinstance(event, SelectedEventEnd) or isinstance(
                    candidate, SelectedEventEnd
                ):
                    continue
                same_origin = event.origin is candidate.origin or (
                    isinstance(event.origin, (int, float))
                    and isinstance(candidate.origin, (int, float))
                    and event.origin == candidate.origin
                )
                if (
                    not same_origin
                    or isinstance(event.offset, RuntimeEnd)
                    or isinstance(candidate.offset, RuntimeEnd)
                    or not adds_unrounded(event.offset, candidate.offset)
                ):
                    continue
                lo, hi = _bounds(add_unrounded_us(event.offset, -candidate.offset))
                if lo >= -1e-12 or hi <= 1e-12:
                    larger = event if lo >= -1e-12 else candidate
                    events[index] = replace(
                        larger, rounded=candidate.rounded + event.rounded
                    )
                    break
            else:
                # Crossing fractional sweeps must retain their tails until post
                # has been added; a runtime max here would round too early.
                events.append(event)
        return events

    def _finish_selected(self, event: SelectedEventEnd, duration: Time) -> RuntimeEnd:
        if isinstance(duration, RuntimeEnd):
            raise ValueError("selected post aggregate requires a scalar or swept post")
        if (
            isinstance(duration, (float, int))
            and duration == 0
            and all(
                isinstance(post, (float, int)) and post == 0 for post in event.posts
            )
        ):
            # The physical selection already materialized this exact aggregate.
            return self.book.math.capture(event.rounded[0])
        offsets = tuple(
            offset + post + duration
            for offset, post in zip(event.offsets, event.posts, strict=True)
        )
        physical_offsets = event.offsets
        completed_offsets = offsets
        if not isinstance(event.origin, RuntimeEnd):
            physical_offsets = tuple(event.origin + offset for offset in event.offsets)
            completed_offsets = tuple(event.origin + offset for offset in offsets)
        if isinstance(event.origin, RuntimeEnd):
            selected = self.book.math.selected_end(
                event.selector, completed_offsets, native=event.native
            )
            selected_result = self.book.math.add(
                event.origin, selected, target=selected.register
            )
        else:
            selected_result = self.book.math.selected_end(
                event.selector, completed_offsets, native=event.native
            )
        debt = self.book.math.coverage_debt(physical_offsets, completed_offsets)
        if debt == 0:
            return replace(
                selected_result, covers=(*selected_result.covers, *event.rounded)
            )
        return replace(
            selected_result,
            deferred=(
                *selected_result.deferred,
                *(DeferredCoverage(boundary, debt) for boundary in event.rounded),
            ),
        )

    def _finish(self, prog, event: EventEnd | SelectedEventEnd, duration: Time) -> Time:
        if isinstance(event, SelectedEventEnd):
            return self._finish_selected(event, duration)
        fractional: float | QickParam = 0.0
        registers: list[RuntimeEnd] = []
        for value in (event.origin, event.offset, duration):
            if isinstance(value, RuntimeEnd):
                registers.append(value)
            else:
                if isinstance(value, QickParam) and not value.is_sweep():
                    value = value.start
                fractional = add_unrounded_us(fractional, value)
        static_cycles = event.static_cycles
        if static_cycles is None and isinstance(event.offset, (float, int)):
            static_cycles = Fraction(str(event.offset)) * Fraction(str(get_fclk(prog)))
        if (
            static_cycles is not None
            and not isinstance(duration, (RuntimeEnd, QickParam))
            and not isinstance(event.origin, QickParam)
        ):
            origin = (
                0
                if isinstance(event.origin, RuntimeEnd)
                else round(event.origin * get_fclk(prog))
            )
            duration_cycles = Fraction(str(duration)) * Fraction(str(get_fclk(prog)))
            exact = static_cycles + origin + duration_cycles
            # Apply the shared float-noise policy only to the complete aggregate.
            result: Time = ceil_tick(float(exact)) / get_fclk(prog)
        else:
            result = (
                fractional
                if self.aligned
                else align_end(prog, fractional, event.native)
            )
        for register in registers:
            result = self.book.math.add(register, result)
        if (
            isinstance(result, RuntimeEnd)
            and event.rounded
            and (limits := optional_time_bounds(prog, duration)) is not None
            and limits[0] >= 0
        ):
            covers = [*result.covers, *event.rounded]
            for previous in event.rounded:
                if isinstance(previous, RuntimeEnd):
                    covers.extend(previous.covers)
            result = self.book.remember_table(
                replace(result, covers=tuple(covers)), self.book.table_source(result)
            )
        return result

    def list_time_params(self) -> list[str]:
        return ["t"]

    def get_time_param(self, name: str) -> QickParam:
        if name != "t":
            raise RuntimeError("timeline advances expose only the t parameter")
        if isinstance(self.resolved_time, (RuntimeEnd, TableParam)):
            return self.book.math.time_parameter(self.resolved_time)
        return (
            self.resolved_time
            if isinstance(self.resolved_time, QickParam)
            else QickParam(self.resolved_time)
        )

    def translate(self, prog) -> None:
        pass


class TimelineSync(Delay):
    """Advance reference to a selected end and debit the tracked remaining ends.

    Args:
        book: The program's TimelineBook, which supplies relative ends and
            records their remaining times after reference advances.
        timeline: A declared timeline name to select its end, or None to select
            the maximum of all timeline ends via book.maximum().
        sources: None keeps the timeline selection. A tuple of declared names
            instead selects their maximum with zero, replacing that selection
            rather than adding to it; an empty tuple selects zero. The initial
            timeline selection is still resolved before this override.
        close_adc: False leaves ADC selection unchanged. True lets the existing
            all-timeline shot closure include actual ADC ends with no compile-time
            upper bound. It only affects book.maximum() when timeline is None;
            sources, when supplied, still overrides the selected end. This flag
            is for shot closure, not ordinary author delay_by_timeline. Finite ADC tails keep
            the constant shell WAIT and its slack checks.
    """

    def __repr__(self) -> str:
        # QICK eagerly formats macros even when debug logging is disabled.
        return f"{type(self).__name__}()"

    def __init__(
        self,
        book: TimelineBook,
        timeline: str | None,
        *,
        sources: tuple[str, ...] | None = None,
        close_adc: bool = False,
    ):
        super().__init__(t=0, auto=False)
        self.book = book
        self.timeline = timeline
        self.sources = sources
        self.close_adc = close_adc

    def preprocess(self, prog) -> None:
        self.t = (
            self.book.maximum(close_adc=self.close_adc)
            if self.timeline is None
            else self.book.end(self.timeline)
        )
        if self.sources is not None:
            self.t = self.book.math.join(
                [0.0, *(self.book.end(name) for name in self.sources)]
            )
        if isinstance(self.t, RuntimeEnd):
            # Split a nonnegative register + literal advance at translation;
            # closure consumes the value without allocating storage or touching s14.
            placed = self.book.math.place(self.t)
            self.literal_advance = (
                placed.offset
                if placed.offset > 0
                and placed.minimum is not None
                and placed.minimum >= placed.offset
                else 0
            )
            self.t_regs["t"] = (
                placed.register
                if self.literal_advance
                else self.book.math.cycles(placed).register
            )
            if placed.register == "s0":
                # An advance equal at every point needs only its literal.
                self.t_regs["t"], self.literal_advance = placed.offset, 0
            self.book.native_only = True
            try:
                if self.t.minimum is not None:
                    prog.decrement_timestamps(self.t.minimum / get_fclk(prog))
            finally:
                self.book.native_only = False
            self.book.decrement(self.t)
        else:
            super().preprocess(prog)

    def expand(self, prog: QickProgramV2) -> list[AsmInst]:
        """Return native reference advances for the preprocessed QICK program."""
        operations = super().expand(prog)
        if isinstance(self.t, RuntimeEnd) and self.literal_advance:
            operations.append(
                AsmInst(
                    inst={
                        "CMD": "TIME",
                        "C_OP": "inc_ref",
                        "LIT": f"#{self.literal_advance}",
                    },
                    addr_inc=1,
                )
            )
        return operations


class ZeroEntryReferenceEnter:
    """Isolate the constant-zero loop namespace without moving reference."""

    def __init__(self, book: TimelineBook, timeline: str, counter: str | None = None):
        self.book = book
        self.timeline = timeline
        self.counter = counter

    def prepare(self, prog, entry: PathState) -> None:
        """Start reference debits and guards for the loop entered at entry."""
        if self.counter is not None:
            prog.add_reg(self.counter)
        parent = self.timeline
        external = entry.ends.copy()
        del external[parent]
        self.book.repeats.append(
            RepeatFrame(
                parent,
                external,
                entry,
                self.book.snapshot_native_expressions(prog),
                pulse_guards={ch: _PulseGuard(ch) for ch in prog.gen_chs},
                entry_math=self.book.math,
            )
        )
        self.book.ends = {parent: 0.0}


class ZeroEntryReferenceExit(Macro):
    """Restore outer ends using only the body's explicit reference advances."""

    def __repr__(self) -> str:
        # QICK eagerly formats macros even when debug logging is disabled.
        return f"{type(self).__name__}()"

    def __init__(
        self,
        book: TimelineBook,
        count: int,
        maximum: int | None,
        *,
        variable: bool = False,
        iterations: int | str = 1,
        axis: str,
    ):
        self.book = book
        self.axis = axis
        self.iterations = iterations
        self.count = count
        self.maximum = maximum
        self.variable = variable

    def preprocess(self, prog) -> None:
        frame = self.book.repeats.pop()
        if self.count == 0:
            prog._time_bounds.defined.intersection_update(frame.entry_state.defined)
        self._check_pulse_guards(frame)
        if self.maximum is None or self.maximum >= 2:
            self.book.check_reference_adc_backedge(prog, frame)
        variable = self.variable or frame.variable
        if variable and _bounds(frame.advance)[0] < -1e-12:
            raise ValueError(
                "repeat cannot prove minimum reference advance at every sweep point"
            )
        generated_gens = {
            ch: self.book.channel_end(prog, ch, generator=True)
            for ch in frame.written_gens
        }
        generated_ros = {
            ch: self.book.channel_end(prog, ch, generator=False)
            for ch in frame.written_ros
        }
        if variable:
            frame.promote(prog, generated_gens, generated_ros)
        # The static envelope serves native overlap proof only; runtime tails
        # below restore exact relative values for shell and native consumers.
        self.book.native_only = True
        try:
            frame.rebase_native(prog, self.count)
        finally:
            self.book.native_only = False
        if self.book.repeats:
            self.book.repeats[-1].written_gens.update(frame.written_gens)
            self.book.repeats[-1].written_ros.update(frame.written_ros)
        self.book.ends = frame.external
        # Pulse summaries already include every inner iteration's debit.
        static: dict[str, Time] = {
            name: end
            for name, end in self.book.ends.items()
            if not isinstance(end, RuntimeEnd)
        }
        runtime: dict[str, Time] = {}
        for name, end in self.book.ends.items():
            if isinstance(end, RuntimeEnd):
                limits = optional_time_bounds(prog, frame.entry_state.ends[name])
                debit = _bounds(frame.advance)[0] * self.count
                upper = (
                    None
                    if limits is None
                    else max(0, round((limits[1] - debit) * get_fclk(prog)))
                )
                runtime[name] = (
                    RuntimeEnd(end.storage, 0, upper)
                    if variable
                    else self.book.math.floor(end, frame.advance * self.count)
                )
        self.book.ends = static
        self.book.decrement(frame.advance * self.count, observe_pulses=False)
        self.book.ends.update(runtime)
        if variable and self.book.repeats:
            self.book.repeats[-1].variable = True
        self.book.ends[frame.parent] = 0.0
        self._restore_native(prog, frame, variable=variable)
        frame.restore_expressions(
            prog,
            self.book.repeat_count(prog, self.iterations, self.count, self.maximum),
            generated_gens,
            generated_ros,
            axis=self.axis,
        )

    def _check_pulse_guards(self, frame: RepeatFrame) -> None:
        """Validate bounded backedges and propagate author-owned unknown segments."""
        for ch, guard in frame.pulse_guards.items():
            if self.maximum is None:
                repeated = _PulseGuard(ch, unbounded=True)
            else:
                repeated = guard.repeated(self.count, self.maximum)
                repeated.require((frame.entry_state.gens[ch],), repeated.limits)
            if self.book.repeats:
                self.book.repeats[-1].pulse_guards[ch].then(repeated)

    def _restore_native(self, prog, frame: RepeatFrame, *, variable: bool) -> None:
        for tails, initial, current, written, generator in (
            (
                frame.tail_gens,
                frame.entry_state.runtime_gens,
                self.book.runtime_gens,
                frame.written_gens,
                True,
            ),
            (
                frame.tail_ros,
                frame.entry_state.runtime_ros,
                self.book.runtime_ros,
                frame.written_ros,
                False,
            ),
        ):
            if variable:
                for ch, end in tails.items():
                    upper = (
                        end.maximum
                        if ch in written or end.maximum is None
                        else max(
                            0,
                            end.maximum
                            - round(
                                _bounds(frame.advance)[0] * self.count * get_fclk(prog)
                            ),
                        )
                    )
                    current[ch] = RuntimeEnd(end.storage, 0, upper)
            else:
                for ch, end in initial.items():
                    if ch not in written:
                        remaining = self.book.math.floor(
                            end, frame.advance * self.count
                        )
                        if isinstance(remaining, RuntimeEnd):
                            current[ch] = remaining
                        else:
                            current.pop(ch, None)
            for ch, end in current.items():
                self.book.native_timestamp(
                    prog,
                    end,
                    gen_ch=ch if generator else None,
                    ro_ch=None if generator else ch,
                )


class RepeatLoweringEnter(Macro):
    """Choose one lowering from recorded structure and the incoming end."""

    def __repr__(self) -> str:
        # QICK eagerly formats macros even when debug logging is disabled.
        return f"{type(self).__name__}()"

    def __init__(self, book: TimelineBook, parent: str, counter: str | None):
        self.book = book
        self.parent = parent
        self.tail_sync = False
        self.reference = ZeroEntryReferenceEnter(book, parent, counter)
        self.accumulator = LoopTimelineEnter(book, parent, counter)
        self.constant = False
        self.counter = counter
        self.iterations: int | str = 0
        self.maximum: int | None = None
        self.counter_writers: tuple[Macro, ...] = ()

    def preprocess(self, prog) -> None:
        self.state = self.book.capture(prog)
        self.selections = prog._time_bounds.enter_selection_loop()
        if self.counter is not None:
            maximum = self.maximum
            # Only a certified count supplies an implicit finite index range.
            # Arbitrary author counts retain their runtime-only contract.
            if (
                maximum is None
                and isinstance(self.iterations, str)
                and not prog._time_bounds.author_source(self.iterations)
            ):
                maximum = prog._time_bounds.describe(prog, self.iterations).maximum
            if maximum is not None:
                prog._time_bounds.register(
                    self.counter,
                    CycleBounds(0, max(0, maximum - 1)),
                    self.counter_writers,
                    (),
                )
        incoming = self.book.end(self.parent)
        self.constant = (
            self.tail_sync
            and not isinstance(incoming, RuntimeEnd)
            and _bounds(incoming) == (0.0, 0.0)
        )
        if self.tail_sync and not self.constant:
            warnings.warn(
                "Repeat entry is not constant zero; add delay_by_timeline() before the loop to avoid a tail register",
                UserWarning,
                stacklevel=2,
            )
        if self.constant:
            self.reference.prepare(prog, self.state)
        else:
            self.accumulator.prepare(prog, self.state)

    def translate(self, prog) -> None:
        pass


class RepeatTimelineBody(Macro):
    """Capture an iteration origin only when body clobbers require recovery."""

    def __repr__(self) -> str:
        # QICK eagerly formats macros even when debug logging is disabled.
        return f"{type(self).__name__}()"

    def __init__(self, entry: RepeatLoweringEnter):
        self.entry = entry

    def preprocess(self, prog) -> None:
        del prog  # QICK's override keeps the public keyword parameter name.
        if not self.entry.constant:
            frame = self.entry.accumulator.frame
            self.entry.book.math.operations.append(
                WriteReg(dst=frame.origin.register, src="s_out_time")
            )
            frame.recording = True

    def translate(self, prog) -> None:
        pass


class RepeatTimelineCapture(Macro):
    """Capture the pointer after the loop, including the zero-iteration path."""

    def __repr__(self) -> str:
        # QICK eagerly formats macros even when debug logging is disabled.
        return f"{type(self).__name__}()"

    def __init__(self, entry: RepeatLoweringEnter):
        self.entry = entry

    def preprocess(self, prog) -> None:
        # The native closing shell leaves the counter at n, outside its body's
        # zero-based index range. Do not export that proof past the backedge.
        if self.entry.counter is not None:
            prog._time_bounds.defined.discard(self.entry.counter)
        if not self.entry.constant:
            accumulator = self.entry.accumulator
            self.entry.book.math.operations.append(
                WriteReg(dst=accumulator.frame.origin.register, src="s_out_time")
            )
            self.entry.book.math.operations.extend(accumulator.post_operations)

    def translate(self, prog) -> None:
        pass


class RepeatLoweringExit(Macro):
    """Close the selected lowering without adding an implicit synchronization."""

    def __repr__(self) -> str:
        # QICK eagerly formats macros even when debug logging is disabled.
        return f"{type(self).__name__}()"

    def __init__(
        self,
        entry: RepeatLoweringEnter,
        iterations: int | str,
        minimum: int,
        maximum: int | None,
        axis: str,
    ):
        self.entry = entry
        self.iterations = iterations
        self.minimum = minimum
        self.maximum = maximum
        self.axis = axis
        self.accumulator = LoopTimelineExit(
            entry.accumulator, iterations, minimum, maximum
        )
        self.reference = ZeroEntryReferenceExit(
            entry.book,
            minimum,
            maximum,
            variable=isinstance(iterations, str)
            and (maximum is None or minimum != maximum),
            iterations=iterations,
            axis=axis,
        )

    def preprocess(self, prog) -> None:
        self._count_reads()
        if self.entry.constant:
            self.reference.preprocess(prog)
        else:
            self.accumulator.preprocess(prog)
        if self.minimum == 0:
            prog._time_bounds.defined.intersection_update(self.entry.state.defined)
        prog._time_bounds.exit_selection_loop(
            self.entry.selections, self.minimum, self.maximum
        )

    def _count_reads(self) -> None:
        counts = self.entry.book.read_counts
        for ch, initial in self.entry.state.read_counts.items():
            per_iteration = counts[ch] - initial
            if self.minimum == self.maximum:
                counts[ch] = initial + self.minimum * per_iteration
            elif per_iteration:
                raise ValueError(
                    f"Repeat {self.axis!r}: ADC {ch} has {per_iteration} reads per iteration "
                    f"with variable count register {self.iterations!r} "
                    f"(entry -> {initial}, after one iteration -> {counts[ch]})"
                )

    def translate(self, prog) -> None:
        pass


class ModuleEmission(TimedMacro):
    """One occurrence of a declared module, lowered through the shared compiler.

    owner is the borrowed declaration object, macros are fresh native operations,
    and tag identifies this occurrence's first timed operation in get_time_param.
    Construction and timing placement are owned by TimelineProgramV2.emit.
    """

    def __repr__(self) -> str:
        # QICK eagerly formats macros even when debug logging is disabled.
        return f"{type(self).__name__}()"

    def __init__(self, owner: Module, macros: list[Macro], tag: str | None):
        super().__init__(tag=tag)
        self.owner = owner
        self.macros = macros
        self.finishers: list[PreparedTimelineMacro] = []

    def preprocess(self, prog) -> None:
        """Collect actual ends at a common origin; an advance adds post then rounds."""
        previous_guards = prog._timeline_book.reference_guards
        try:
            pending: dict[str, list[EventEnd | SelectedEventEnd]] = {}
            self.finishers = []
            readout = False
            for macro in self.macros:
                source = (
                    macro.source if isinstance(macro, PreparedTimelineMacro) else macro
                )
                if isinstance(source, ReadoutEmission):
                    readout = True
                if isinstance(
                    source,
                    (
                        TimelinePlacedPulse,
                        TimelinePlacedConfig,
                        TimelinePlacedTrigger,
                        TimelineSelectedPulse,
                    ),
                ):
                    start = source.book.end(source.timeline)
                    macro.preprocess(prog)
                    # Readout owns generator completion, not its independent ADC trigger.
                    if not (readout and isinstance(source, TimelinePlacedTrigger)):
                        pending.setdefault(source.timeline, []).append(source.event_end)
                    source.book.ends[source.timeline] = start
                else:
                    if isinstance(source, TimelineAdvance):
                        source.event_ends = tuple(pending.pop(source.timeline, ()))
                    macro.preprocess(prog)
            for timeline, ends in pending.items():
                advance = TimelineAdvance(prog._timeline_book, timeline, 0.0)
                advance.event_ends = tuple(ends)
                finisher = PreparedTimelineMacro(prog._timeline_book, advance)
                finisher.preprocess(prog)
                self.finishers.append(finisher)
        finally:
            prog._timeline_book.reference_guards = previous_guards

    def translate(self, prog) -> None:
        """Translate lowered operations through the program's shared compiler."""
        for macro in [*self.macros, *self.finishers]:
            macro.translate(prog)

    def get_time_param(self, name: str) -> QickParam:
        """Return first-event timing; absent events/parameters raise RuntimeError."""
        for macro in self.macros:
            if isinstance(macro, TimedMacro) and macro.list_time_params():
                return macro.get_time_param(name)
        raise RuntimeError("this emission has no timed operations")

    def list_time_params(self) -> list[str]:
        """List first-event parameter names, or [] for an untimed emission."""
        for macro in self.macros:
            if isinstance(macro, TimedMacro) and macro.list_time_params():
                return macro.list_time_params()
        return []


class ReferenceGuard(Macro):
    """Mark the start/end of reference-preserving module lowering.

    timeline is the parent placement target. Enter validates it even for empty
    groups. enter=True starts the protected region; False closes it.
    ModuleEmission also restores depth when a child fails during preprocessing.
    """

    def __repr__(self) -> str:
        # QICK eagerly formats macros even when debug logging is disabled.
        return f"{type(self).__name__}()"

    def __init__(self, book: TimelineBook, timeline: str, *, enter: bool):
        self.book = book
        self.timeline = timeline
        self.enter = enter

    def preprocess(self, prog) -> None:
        super().preprocess(prog)
        if self.enter:
            self.book.end(self.timeline)
            self.book.reference_guards += 1
        else:
            self.book.reference_guards -= 1

    def translate(self, prog) -> None:
        pass


class NativeTimelineDelay(TimedMacro):
    """Keep QICK auto-delay channel selection while consuming runtime tails."""

    def __repr__(self) -> str:
        # QICK eagerly formats macros even when debug logging is disabled.
        return f"{type(self).__name__}()"

    def __init__(self, book: TimelineBook, source: Delay):
        super().__init__(tag=getattr(source, "tag", None))
        self.book = book
        self.source = source
        self.actual_time: RuntimeEnd | None = None

    def preprocess(self, prog) -> None:
        auto = self.book.channel_maximum(
            prog, gens=self.source.gens, ros=self.source.ros
        )
        if isinstance(self.source.t, TableParam) and not isinstance(auto, RuntimeEnd):
            maximum = prog.get_max_timestamp(gens=self.source.gens, ros=self.source.ros)
            if isinstance(maximum, QickParam) and not maximum.is_sweep():
                maximum = maximum.start
            original = self.source.t
            self.source.t = original + maximum
            self.source.auto = False
            try:
                self.source.preprocess(prog)
            finally:
                self.source.t = original
                self.source.auto = True
            return
        if not isinstance(auto, RuntimeEnd):
            self.source.preprocess(prog)
            return
        actual = self.book.math.add(
            auto,
            self.source.t
            if isinstance(self.source.t, TableParam)
            else step_time(prog, self.source.t),
        )
        self.actual_time = actual
        original = self.source.t
        if isinstance(original, TableParam):
            # QICK only allocates metadata here; the real operand is actual.
            self.source.t = 0.0
        self.book.native_only = True
        try:
            self.source.preprocess(prog)
        finally:
            self.source.t = original
            self.book.native_only = False
        self.source.t_regs["t"] = self.book.math.cycles(actual).register
        self.book.decrement(actual)

    def translate(self, prog) -> None:
        self.source.translate(prog)

    def get_time_param(self, name: str) -> QickParam:
        if name == "t" and self.actual_time is not None:
            return self.book.math.time_parameter(self.actual_time)
        return self.source.get_time_param(name)

    def list_time_params(self) -> list[str]:
        return self.source.list_time_params()


# Timeline macros that, like TIME_READERS, only read their converted times.
_TIMELINE_READERS = {TimelineSync, TimelineObservedTrigger, TimelinePlacedTrigger}


def executed_source(macro: Macro) -> Macro:
    """Return the macro whose preprocess and instructions a wrapper runs unchanged."""
    while isinstance(
        macro,
        (
            PreparedTimelineMacro,
            NativeTimelineDelay,
            TimelineRuntimeAdvance,
            TimelineObservedPulse,
            TimelinePlacedConfig,
            TimelineSelectedPulse,
        ),
    ):
        macro = macro.source
    return macro


class PreparedTimelineMacro(TimedMacro):
    """Keep cycle arithmetic at the native operation's execution position.

    An author may append one macro object several times. QICK keeps the time
    registers on that object, so each occurrence here holds its own records and
    lends them to the object while QICK uses it.
    """

    def __repr__(self) -> str:
        # QICK eagerly formats macros even when debug logging is disabled.
        return f"{type(self).__name__}()"

    def __init__(self, book: TimelineBook, source: Macro):
        super().__init__(tag=getattr(source, "tag", None))
        self.book = book
        self.source = (
            NativeTimelineDelay(book, source)
            if isinstance(source, Delay) and source.auto
            else source
        )
        self.records: tuple[dict[str, QickParam], dict[str, int | str]] = {}, {}

    def _lend_records(self) -> None:
        native = executed_source(self.source)
        if isinstance(native, TimedMacro):
            native.t_params, native.t_regs = self.records

    def preprocess(self, prog) -> None:
        self.records = {}, {}
        self._lend_records()
        self.math = RuntimeMath(prog)
        previous = self.book.math if self.book.preparing else None
        previous_origin = prog._time_origin
        self.book.math = self.math
        self.book.preparing += 1
        try:
            prog._time_origin = self.source
            self._preprocess_source(prog)
            timing_source = (
                self.source.source
                if isinstance(
                    self.source,
                    (
                        NativeTimelineDelay,
                        TimelineRuntimeAdvance,
                        TimelineObservedPulse,
                        TimelinePlacedConfig,
                    ),
                )
                else self.source
            )
            if isinstance(timing_source, TimedMacro):
                prog._time_bounds.time_parameters(timing_source)
            prog._time_bounds.activate(self.source)
            self.book.observe_write(prog, self.source)
            if self.book.loop_timelines and self.book.loop_timelines[-1].recording:
                self.book.loop_timelines[-1].body_math.append(self.math)
        finally:
            prog._time_origin = previous_origin
            self.book.preparing -= 1
            if previous is not None:
                self.book.math = previous

    def _preprocess_source(self, prog) -> None:
        # ADR-0083: count QICK's trigger increments, including unwrapped triggers
        # inside native macros. Restore the counter so nested wrappers do not
        # count the same trigger twice.
        before = {ch: ro["trigs"] for ch, ro in prog.ro_chs.items()}
        kind = type(executed_source(self.source))
        reads_times = kind in TIME_READERS or kind in _TIMELINE_READERS
        with prog.shared_sweep_registers() if reads_times else nullcontext([]) as sums:
            self.source.preprocess(prog)
        self.math.operations.extend(sums)
        for ch, ro in prog.ro_chs.items():
            self.book.read_counts[ch] += ro["trigs"] - before[ch]
            ro["trigs"] = before[ch]

    def translate(self, prog) -> None:
        previous = prog._time_origin
        try:
            prog._time_origin = self.math
            self.math.translate(prog)
            prog._time_origin = self.source
            self._lend_records()
            self.source.translate(prog)
        finally:
            prog._time_origin = previous

    def list_time_params(self) -> list[str]:
        self._lend_records()
        return (
            self.source.list_time_params()
            if isinstance(self.source, TimedMacro)
            else []
        )

    def get_time_param(self, name: str) -> QickParam:
        if not isinstance(self.source, TimedMacro):
            raise RuntimeError("this operation has no time parameters")
        self._lend_records()
        value = self.source.get_time_param(name)
        return (
            self.math.time_parameter(value) if isinstance(value, TableParam) else value
        )


class FixedRepeatLoop(MarkedOpenLoop):
    """Native fixed loop paired with the exact writer that closes its counter.

    index is Repeat-owned metadata; closing is the native matching backedge.
    The original QICK preprocess/expand behavior is unchanged. Keeping both
    identities lets the range proof reject unrelated counter writes even when
    this loop is nested inside a module emission rather than in loop_dict.
    """

    def __repr__(self) -> str:
        # QICK eagerly formats macros even when debug logging is disabled.
        return f"{type(self).__name__}()"

    def __init__(self, name: str, count: int):
        super().__init__(name=name, n=count)
        self.index = FixedLoopIndex(name, name, count)
        self.closing = MarkedCloseLoop()


class PreparedTimelineOpenLoop(PreparedTimelineMacro, OpenLoop):
    """Preserve QICK loop discovery while tracking the actual write origin."""

    def __init__(self, book: TimelineBook, source: OpenLoop):
        super().__init__(book, source)
        self.name = source.name
        self.n = source.n


class TimeProducer(Macro):
    def __repr__(self) -> str:
        # QICK eagerly formats macros even when debug logging is disabled.
        return f"{type(self).__name__}()"

    def __init__(
        self,
        register: str,
        limits: CycleBounds,
        macros: list[Macro],
        dependencies: tuple[str, ...],
        dependency_ranges: Mapping[str, CycleBounds],
        selection: TableSelection | None = None,
    ):
        self.selection = selection
        self.register = register
        self.limits = limits
        self.macros = macros
        self.dependencies = dependencies
        self.dependency_ranges = dict(dependency_ranges)
        self.prepared: list[PreparedTimelineMacro] = []

    def preprocess(self, prog) -> None:
        self.prepared = [
            PreparedTimelineMacro(prog._timeline_book, macro) for macro in self.macros
        ]
        prog._time_bounds.capture_inputs(
            prog, self.register, self.dependencies, self.dependency_ranges
        )
        for macro in self.prepared:
            macro.preprocess(prog)
        prog._time_bounds.defined.add(self.register)
        if self.selection is not None:
            prog._time_bounds.selection_at_position[self.register] = (
                SelectionProvenance(self.selection)
            )
        prog._timeline_book.observe_selection(prog, self.register, self.selection)

    def translate(self, prog) -> None:
        for macro in self.prepared:
            macro.translate(prog)


class BranchCases:
    """Collect native macro lists without executing any case at build time."""

    def __init__(self, prog, by: str):
        self.prog = prog
        self.by = by
        self.cases: dict[int, list[Macro]] = {}
        self.active = False

    @contextmanager
    def case(self, index: int) -> Generator[str]:
        """Record the zero-based selector point; omitted points do nothing.

        Yield the implicit timeline name <by>[<index>], which shadows the
        surrounding default. Only it and its local forks are accessible.
        Cases may be declared in any order. Duplicate indices and nested cases
        raise ValueError. Non-integer or out-of-range indices fail at compile.
        """
        if self.active:
            raise ValueError("branch.case cannot overlap another case")
        if index in self.cases:
            raise ValueError(f"duplicate branch case index: {index}")
        self.active = True
        start = len(self.prog.macro_list)
        name = f"{self.by}[{index}]"
        try:
            # Share the program's region stack to report the innermost illegal jump scope.
            with (
                self.prog._timeline_jumps.region(f"Branch {self.by!r} case {index}"),
                self.prog.timeline(name),
            ):
                yield name
        finally:
            self.cases[index] = self.prog.macro_list[start:]
            del self.prog.macro_list[start:]
            self.active = False


def _same_times(values: Sequence[Time]) -> bool:
    first = values[0]
    return all(
        value is first
        or (
            not isinstance(value, RuntimeEnd)
            and not isinstance(first, RuntimeEnd)
            and all(abs(v) < 1e-12 for v in _bounds(value - first))
        )
        for value in values
    )


class TimelineBranch(Macro):
    def __repr__(self) -> str:
        # QICK eagerly formats macros even when debug logging is disabled.
        return f"{type(self).__name__}()"

    def __init__(
        self,
        book: TimelineBook,
        by: str,
        cases: dict[int, list[Macro]],
        name: str,
        *,
        align_timeline: bool,
        timeline: str,
    ):
        self.book = book
        self.by = by
        self.timeline = timeline
        self.align_timeline = align_timeline
        self.indexed_cases = cases
        # Producer audits visit declared bodies before prepare.
        self.cases: list[list[Macro]] = list(cases.values())
        self.name = name
        self.prepared: list[list[PreparedTimelineMacro]] = []

    def preprocess(self, prog) -> None:
        if self.by not in prog.loop_dict:
            raise ValueError(
                f"{self.by}: Branch requires a sweep selector, not measurement feedback"
            )
        count = prog.loop_dict[self.by]
        for index in self.indexed_cases:
            if type(index) is not int or not 0 <= index < count:
                raise ValueError(
                    f"{self.by}: branch case index {index!r} must be an integer in 0..{count - 1}"
                )
        self.cases = [self.indexed_cases.get(index, []) for index in range(count)]
        self.book.end(self.timeline)
        initial = self.book.ends.copy()
        self._capture_entry(prog, initial)
        entry = self._capture_path(prog)
        outer_used = self.book.used
        pins = prog._timeline_live_registers() | {
            *held_registers([*self.entry_inputs.values(), *self.captured_ends])
        }
        states: list[PathState] = []
        self.prepared = []
        for index, case in enumerate(self.cases):
            # Keep registers live across separately compiled cases, but restart
            # path-local timing and read counts from the Branch entry.
            self.book.restore(prog, replace(entry, pinned=pins))
            self.prepared.append(self._prepare_case(prog, case, index, initial))
            states.append(self._capture_path(prog))
            pins = prog._timeline_live_registers()
        self._check_read_counts(states)
        self.book.restore(prog, replace(states[-1], pinned=pins))
        used = set().union(
            *((state.used or set()) & initial.keys() for state in states)
        )
        if outer_used is not None:
            outer_used.update(used)
        self._merge_frames(prog, [state.repeat_frames for state in states])
        prog._time_bounds.defined = set.intersection(
            *(state.defined for state in states)
        )
        prog._time_bounds.merge_selections([state.selections for state in states])
        results = [{name: state.ends[name] for name in initial} for state in states]
        self._merge_expressions(prog, states)
        self.book.used = outer_used
        self.tails = [RuntimeMath(prog) for _ in results]
        self.result_math = RuntimeMath(prog)
        self._merge_ends(prog, initial, results, used)
        self._merge_native(
            prog,
            [{**state.gens, **state.runtime_gens} for state in states],
            results,
            generator=True,
        )
        self._merge_native(
            prog,
            [{**state.ros, **state.runtime_ros} for state in states],
            results,
            generator=False,
        )
        self.book.pinned = entry.pinned.copy()

    def _check_read_counts(self, states: list[PathState]) -> None:
        for ch, count in states[0].read_counts.items():
            if any(state.read_counts[ch] != count for state in states[1:]):
                cases = ", ".join(
                    f"case {index} -> {state.read_counts[ch]}"
                    for index, state in enumerate(states)
                )
                raise ValueError(
                    f"Branch {self.by!r}: ADC {ch} reads differ across cases: {cases}"
                )

    def _capture_entry(self, prog, initial: dict[str, Time]) -> None:
        self.entry_math = RuntimeMath(prog)
        self.entry_inputs: dict[CycleAxis, RuntimeEnd] = {}
        if self.align_timeline:
            registers = prog._time_bounds.defined | self.book.source_expressions.keys()
            registers |= {
                macro.iterations
                for case in self.cases
                for macro in case
                if isinstance(macro, (LoopTimelineExit, RepeatLoweringExit))
                and isinstance(macro.iterations, str)
            }
            for register in registers:
                expression = (
                    self.entry_math.source(register, author=True).expression
                    if register not in self.book.source_expressions
                    and prog._time_bounds.author_source(register)
                    and register not in prog.loop_dict
                    else source_expression(prog, register)
                )
                self.book.source_expressions.setdefault(register, expression)
                for variable in time_variables(expression):
                    if not variable.producer.axes or (
                        variable.producer.points is not None
                        and variable.name in prog.reg_dict
                    ):
                        self.entry_inputs[variable] = self.entry_math.snapshot(
                            RuntimeEnd(
                                variable.name,
                                variable.minimum,
                                variable.maximum,
                                expression=expression,
                            )
                        )
        self.captured_ends = [
            self.entry_math.snapshot(end)
            for end in initial.values()
            if self.align_timeline and isinstance(end, RuntimeEnd)
        ]

    def _merge_ends(
        self,
        prog,
        initial: dict[str, Time],
        results: list[dict[str, Time]],
        used: set[str],
    ) -> None:
        self.book.ends = {}
        for name in initial:
            values = [result[name] for result in results]
            if name not in used:
                self.book.ends[name] = initial[name]
            elif not self.align_timeline:
                self.book.ends[name] = self._merge_values(prog, values, force=True)
            else:
                self.book.ends[name] = self.result_math.join(
                    values, self.entry_inputs, self.captured_ends
                )

    def _prepare_case(
        self, prog, case: list[Macro], index: int, initial: dict[str, Time]
    ) -> list[PreparedTimelineMacro]:
        case_name = f"{self.by}[{index}]"
        # Hide all outer names while the implicit fork and its local forks live.
        self.book.ends = {case_name: initial[self.timeline]}
        self.book.used = set()
        prepared = [PreparedTimelineMacro(self.book, macro) for macro in case]
        self.book.case_path.append((self.by, index))
        try:
            for macro in prepared:
                macro.preprocess(prog)
        finally:
            self.book.case_path.pop()
        case_end = self.book.end(case_name)
        self.book.ends = {**initial, self.timeline: case_end}
        self.book.used = {self.timeline}
        return prepared

    def _capture_path(self, prog) -> PathState:
        # The join needs an expression on every declared channel of every path.
        return replace(
            self.book.capture(prog),
            native_expressions=self.book.snapshot_native_expressions(prog),
        )

    def _merge_expressions(self, prog, states: list[PathState]) -> None:
        self.book.unknown_native_adcs = set().union(
            *(state.unknown_native_adcs for state in states)
        )
        self.book.native_expressions = {
            key: select_time(
                source_expression(prog, self.by),
                tuple(state.native_expressions[key] for state in states),
            )
            for key in states[0].native_expressions
        }
        self.book.source_expressions = {
            name: select_time(
                source_expression(prog, self.by),
                tuple(state.source_expressions[name] for state in states),
            )
            for name in set.intersection(
                *(set(state.source_expressions) for state in states)
            )
        }

    def _merge_values(self, prog, values: list[Time], *, force: bool = False) -> Time:
        if not force and _same_times(values):
            return values[0]
        limits = [optional_time_bounds(prog, value) for value in values]
        finite = [limit for limit in limits if limit is not None]
        bounded = len(finite) == len(limits)
        merged = RuntimeEnd(
            self.result_math.allocate(),
            round(min(lo for lo, _ in finite) * get_fclk(prog)) if bounded else None,
            round(max(hi for _, hi in finite) * get_fclk(prog)) if bounded else None,
            expression=self.book.selected_expression(prog, self.by, values),
        )
        for tail, value in zip(self.tails, values, strict=True):
            operand = tail.cycles(value)
            tail.operations.append(WriteReg(dst=merged.register, src=operand.register))
        return self.book.remember_table(
            merged, self.result_math.table_choice(values, selector=self.by)
        )

    def _merge_native(
        self,
        prog,
        snapshots: list[dict[int, Time]],
        results: list[dict[str, Time]],
        *,
        generator: bool,
    ) -> None:
        channels = self.book.runtime_gens if generator else self.book.runtime_ros
        channels.clear()
        for ch in snapshots[0]:
            values = [snapshot[ch] for snapshot in snapshots]
            matching = next(
                (
                    name
                    for name in self.book.ends
                    if not self.align_timeline
                    and all(
                        _same_times([snapshot[ch], result[name]])
                        for snapshot, result in zip(snapshots, results, strict=True)
                    )
                ),
                None,
            )
            value = (
                self.book.ends[matching]
                if matching is not None
                else self._merge_values(prog, values)
            )
            if isinstance(value, RuntimeEnd):
                channels[ch] = value
            for name, end in self.book.ends.items():
                if isinstance(end, RuntimeEnd) and all(
                    self.result_math.covers(result[name], snapshot[ch])
                    for snapshot, result in zip(snapshots, results, strict=True)
                ):
                    self.book.ends[name] = self.book.remember_table(
                        replace(end, covers=(*end.covers, value)),
                        self.book.table_source(end),
                    )
            self.book.native_timestamp(
                prog,
                value,
                gen_ch=ch if generator else None,
                ro_ch=None if generator else ch,
            )

    def _merge_frames(self, prog, paths: list[tuple[RepeatFrameSnapshot, ...]]) -> None:
        for index, frame in enumerate(self.book.repeats):
            snapshots = [path[index] for path in paths]
            frame.merge_expression_advance(prog, self.by, snapshots)
            advances = [snapshot.advance for snapshot in snapshots]
            frame.advance = (
                advances[0]
                if _same_times(advances)
                else min(_bounds(value)[0] for value in advances)
            )
            frame.variable = any(
                snapshot.variable for snapshot in snapshots
            ) or not _same_times(advances)
            frame.written_gens = set.union(*(path.written_gens for path in snapshots))
            frame.written_ros = set.union(*(path.written_ros for path in snapshots))
            for ch in frame.pulse_guards:
                guards = [snapshot.pulse_guards[ch] for snapshot in snapshots]
                frame.pulse_guards[ch] = _PulseGuard(
                    ch,
                    tuple(value for guard in guards for value in guard.shifts),
                    tuple(value for guard in guards for value in guard.floors),
                    tuple(value for guard in guards for value in guard.limits),
                    unbounded=any(guard.unbounded for guard in guards),
                )

    def translate(self, prog) -> None:
        self.entry_math.translate(prog)
        prog.record_meta(
            type="BRANCH_START", name=self.name, info={}, regs={"compare_reg": self.by}
        )
        for index in range(len(self.cases) - 1):
            CondJump(
                label=f"{self.name}_case_{index}",
                arg1=self.by,
                test="Z",
                op="-",
                arg2=index,
            ).translate(prog)
        Jump(label=f"{self.name}_case_{len(self.cases) - 1}").translate(prog)
        for index, (case, tail) in enumerate(
            zip(self.prepared, self.tails, strict=True)
        ):
            prog.record_meta(
                type="BRANCH_CASE_START", name=str(index), info={}, regs={}
            )
            Label(label=f"{self.name}_case_{index}").translate(prog)
            for macro in case:
                macro.translate(prog)
            tail.translate(prog)
            prog.record_meta(type="BRANCH_CASE_END", name=str(index), info={}, regs={})
            Jump(label=f"{self.name}_end").translate(prog)
        prog.record_meta(type="BRANCH_END", name=self.name, info={}, regs={})
        Label(label=f"{self.name}_end").translate(prog)
        self.result_math.translate(prog)
