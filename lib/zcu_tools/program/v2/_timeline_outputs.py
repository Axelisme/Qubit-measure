"""Place timeline-managed outputs while retaining native QICK consumers."""

from dataclasses import replace
from fractions import Fraction
from typing import Literal

from qick.asm_v2 import ConfigReadout, Pulse, QickParam, Trigger

from ._timeline_bounds import bounds as _bounds
from ._timeline_expression import add_time
from ._timeline_guard import PulseGuard as _PulseGuard
from ._timeline_runtime import (
    EventEnd,
    NativeLength,
    NativeTail,
    RuntimeEnd,
    Time,
    align_end,
    ceil_table,
    optional_time_bounds,
    placement_time,
    pulse_expression,
)
from ._timeline_state import TimelineBook
from .macro.structure import (
    TIME_READERS,
    bind_output_time,
    playback_length,
    time_occurrence,
)
from .modules.util import get_fclk
from .table_param import CycleTable, TableParam, add_unrounded_us, adds_unrounded


def _static_ticks(prog, value: float | QickParam) -> int | None:
    if isinstance(value, QickParam):
        if value.is_sweep():
            return None
        value = value.start
    return round(value * get_fclk(prog))


def _pulse_static_cycles(
    prog, ch: int, name: str, start: float | QickParam
) -> Fraction | None:
    ticks = _static_ticks(prog, start)
    length = prog.pulses[name].get_length()
    if ticks is None or isinstance(length, QickParam) and length.is_sweep():
        return None
    scalar = length.start if isinstance(length, QickParam) else length
    clock = prog.soccfg["gens"][ch]["f_fabric"]
    return Fraction(ticks) + Fraction(round(scalar * clock)) * Fraction(
        str(get_fclk(prog))
    ) / Fraction(str(clock))


def _trigger_static_cycles(
    prog, start: float | QickParam, width: float | QickParam
) -> Fraction | None:
    ticks, width_ticks = _static_ticks(prog, start), _static_ticks(prog, width)
    if ticks is None or width_ticks is None:
        return None
    return Fraction(ticks + width_ticks)


class TimelineObservedPulse(Pulse):
    """Delegate native pulses, resolving table and runtime playback per emission."""

    def __repr__(self) -> str:
        # QICK eagerly formats macros even when debug logging is disabled.
        return f"{type(self).__name__}()"

    def __init__(self, book: TimelineBook, source: Pulse):
        # Directly constructed QICK Pulse macros may omit the optional tag.
        super().__init__(
            ch=source.ch, name=source.name, tag=getattr(source, "tag", None)
        )
        self.book = book
        self.source = source
        self.runtime_start: RuntimeEnd | None = None

    def native_length(self, prog) -> NativeLength:
        """Identify this pulse's resolved generator-count lattice."""
        return NativeLength(
            playback_length(prog, self.source),
            prog.soccfg["gens"][self.ch]["f_fabric"],
        )

    def record_native(self, prog, start: float | QickParam | RuntimeEnd) -> None:
        """Compose QICK's native timestamp transfer for a reference Repeat."""
        if not self.book.repeats or self.book.loop_timelines:
            return
        origin = pulse_expression(prog, start)
        length = pulse_expression(prog, self.native_length(prog).value)
        self.book.repeats[-1].pulse_guards[self.ch].then(
            _PulseGuard(self.ch, (length,), (add_time(origin, length),))
        )

    def preprocess(self, prog) -> None:
        start = self.source.t
        if start == "auto":
            start = self.book.channel_end(prog, self.ch, generator=True)
        # Opaque subclasses own preprocessing and may write their own registers.
        if type(self.source) not in TIME_READERS or not isinstance(
            start, (TableParam, RuntimeEnd)
        ):
            if isinstance(start, RuntimeEnd):
                start = prog.get_timestamp(gen_ch=self.ch)
            self.source.preprocess(prog)
            self.record_native(prog, start)
            return

        self.record_native(prog, start)
        native = self.native_length(prog)
        if isinstance(start, TableParam):
            tail = NativeTail(None, start)
            start = self.book.math.capture(start)
        elif start.native is not None:
            tail = start.native
        else:
            self.bind_start(start)
            self.runtime_finish(prog, start, native)
            return

        self._play_from_tail(prog, start, tail, native)

    def _play_from_tail(
        self, prog, start: RuntimeEnd, tail: NativeTail, native: NativeLength
    ) -> None:
        math = self.book.math
        extended = tail.extend(native.value)
        if tail.rounded is None:
            scheduled = math.capture(tail.elapsed)
            self.bind_start(scheduled)
            if extended is not None:
                math.check_end(extended.elapsed)
                prog.set_timestamp(extended.elapsed, gen_ch=self.ch)
                return
        else:
            # The channel end may include a ceil. Native placements round the
            # entire elapsed table once, without pinning the runtime origin.
            correction = add_unrounded_us(tail.nearest(prog), -tail.rounded)
            self.bind_start(start, correction)
            if extended is not None:
                rounded = extended.nearest(prog)
                finish = math.add(start, add_unrounded_us(rounded, -tail.rounded))
                math.check_end(finish)
                self.publish(prog, finish, replace(extended, rounded=rounded))
                return
            scheduled = math.add(start, correction)

        # Keep independent axes separate instead of building a grid.
        self.runtime_finish(prog, scheduled, native)

    def bind_start(self, base: RuntimeEnd, offset: float | QickParam = 0.0) -> None:
        """Bind the checked placement to s14 without touching the author's t."""
        self.runtime_start = self.book.math.event_time(base, offset)
        self.book.math.check_end(self.runtime_start)
        bind_output_time(self.source, self.runtime_start.register)

    def publish(self, prog, finish: RuntimeEnd, tail: NativeTail | None) -> None:
        """Store the channel end and expose its native timestamp when representable."""
        self.book.channel_write(
            prog, self.ch, replace(finish, native=tail), generator=True
        )
        stamp = tail.elapsed if tail is not None and tail.rounded is None else finish
        self.book.native_timestamp(prog, stamp, gen_ch=self.ch)

    def runtime_finish(
        self, prog, scheduled: RuntimeEnd, native: NativeLength
    ) -> RuntimeEnd:
        """Publish the physical boundary and retain a table's fractional tail."""
        finish = self.book.math.add(scheduled, align_end(prog, native.value, native))
        self.book.math.check_end(finish)
        tail = None
        if isinstance(scheduled.storage, CycleTable):
            table = scheduled.storage
            start = TableParam(table.loop, table.words) / get_fclk(prog)
            tail = NativeTail(None, start).extend(native.value)
        if tail is None and isinstance(native.value, TableParam):
            tail = NativeTail(ceil_table(prog, native.value), native.value)
        self.publish(prog, finish, tail)
        return finish

    def translate(self, prog) -> None:
        self.source.translate(prog)

    def get_time_param(self, name: str) -> QickParam:
        if name == "t" and self.runtime_start is not None:
            return self.book.math.time_parameter(self.runtime_start)
        return self.source.get_time_param(name)

    def list_time_params(self) -> list[str]:
        return (
            ["t"] if self.runtime_start is not None else self.source.list_time_params()
        )


class TimelinePlacedPulse(TimelineObservedPulse):
    def __init__(self, book: TimelineBook, timeline: str, source: Pulse):
        if isinstance(source, TimelineObservedPulse):
            source = source.source
        super().__init__(book, source)
        self.timeline = timeline
        self.relative_t: float | QickParam | Literal["auto"] = source.t
        self.event_end = EventEnd(0.0, 0.0)

    def preprocess(self, prog) -> None:
        self.source = time_occurrence(self.source)
        native = self.native_length(prog)
        origin = self.book.end(self.timeline)
        previous = self.book.math.named_boundary(
            self.book.channel_end(prog, self.ch, generator=True)
        )
        auto = self.relative_t == "auto"
        if auto:
            origin = self.book.math.maximum(origin, previous)
        offset = (
            0.0 if self.relative_t == "auto" else placement_time(prog, self.relative_t)
        )
        if isinstance(offset, TableParam) or isinstance(origin, TableParam):
            origin = self.book.math.capture(origin)
        if isinstance(origin, RuntimeEnd):
            scheduled = self.book.math.add(origin, offset)
            self.bind_start(scheduled)
            limits = optional_time_bounds(prog, scheduled)
            if (
                limits is not None
                and optional_time_bounds(prog, previous) is not None
                and not auto
                and not self.book.math.covers(scheduled, previous)
            ):
                raise ValueError(
                    f"{self.timeline}: channel {self.ch} pulse overlap; cannot prove runtime start >= previous end"
                )
            self.book.check_loop_pulse(prog, self.ch, scheduled)
            finish = self.runtime_finish(prog, scheduled, native)
            self.book.record_placed_pulse(prog, self.ch, scheduled)
            if not adds_unrounded(offset, native.value):
                # Different axes meet in cycles, never in a Cartesian table.
                origin, offset = scheduled, 0.0
        else:
            self.source.convert_time(prog, origin + offset, "t")
            actual = self.source.get_time_param("t")
            self.book.math.check_end(actual)
            if isinstance(previous, RuntimeEnd):
                overlap = not self.book.math.covers(actual, previous)
            else:
                overlap = _bounds(actual - previous)[0] < -1e-12
            if overlap and optional_time_bounds(prog, previous) is not None:
                raise ValueError(
                    f"{self.timeline}: channel {self.ch} pulse overlap; cannot prove "
                    "start >= previous end at every sweep point; use timeline_inc"
                )
            raw = add_unrounded_us(actual, native.value)
            finish = align_end(prog, raw, native)
            prog.set_timestamp(raw, gen_ch=self.ch)
            if isinstance(finish, RuntimeEnd) and not isinstance(raw, TableParam):
                self.book.runtime_gens[self.ch] = finish
                self.book.record_native(prog, self.ch, finish, generator=True)
            self.book.record_placed_pulse(prog, self.ch, actual)
            origin, offset = 0.0, actual
        self.event_end = EventEnd(
            origin,
            add_unrounded_us(offset, native.value),
            (finish,),
            _pulse_static_cycles(prog, self.ch, self.name, offset),
            native,
        )
        self.book.set_end(self.timeline, finish)


def _placement(
    prog, book: TimelineBook, timeline: str, relative: float | QickParam
) -> tuple[Time, float | QickParam]:
    origin = book.end(timeline)
    offset = placement_time(prog, relative)
    if isinstance(offset, TableParam) or isinstance(origin, TableParam):
        origin = book.math.capture(origin)
    return origin, offset


class TimelinePlacedConfig(ConfigReadout):
    def __repr__(self) -> str:
        # QICK eagerly formats macros even when debug logging is disabled.
        return f"{type(self).__name__}()"

    def __init__(self, book: TimelineBook, timeline: str, source: ConfigReadout):
        super().__init__(ch=source.ch, name=source.name, tag=source.tag)
        self.book = book
        self.timeline = timeline
        self.relative_t: float | QickParam = source.t
        self.event_end = EventEnd(0.0, 0.0)
        self.runtime_start: RuntimeEnd | None = None

    def preprocess(self, prog) -> None:
        origin, offset = _placement(prog, self.book, self.timeline, self.relative_t)
        if isinstance(origin, RuntimeEnd):
            finish = self.book.math.add(origin, offset)
            self.runtime_start = self.book.math.event_time(finish, 0.0)
            bind_output_time(self, self.runtime_start.register)
            self.event_end = EventEnd(origin, offset)
        else:
            self.convert_time(prog, origin + offset, "t")
            finish = self.get_time_param("t")
            self.event_end = EventEnd(0.0, finish)
        self.book.set_end(self.timeline, self.book.math.maximum(0.0, finish))

    def get_time_param(self, name: str) -> QickParam:
        if name == "t" and self.runtime_start is not None:
            return self.book.math.time_parameter(self.runtime_start)
        return super().get_time_param(name)

    def list_time_params(self) -> list[str]:
        return ["t"] if self.runtime_start is not None else super().list_time_params()


def observe_native_trigger(prog, book: TimelineBook, trigger: Trigger) -> None:
    """Record a built-in Trigger's quantized ADC edges after QICK preprocess."""
    if trigger.t is None:
        book.unknown_native_adcs.update(trigger.ros)
        return
    start = trigger.get_time_param("t")
    for ch in trigger.ros:
        length = prog.ro_chs[ch]["length"] / prog.soccfg["readouts"][ch]["f_output"]
        book.record_native(prog, ch, start + length, generator=False)


class TimelinePlacedTrigger(Trigger):
    def __repr__(self) -> str:
        # QICK eagerly formats macros even when debug logging is disabled.
        return f"{type(self).__name__}()"

    def get_time_param(self, name: str) -> QickParam:
        if name == "t" and self.runtime_start is not None:
            return self.book.math.time_parameter(self.runtime_start)
        return super().get_time_param(name)

    def __init__(self, book: TimelineBook, timeline: str, source: Trigger):
        super().__init__(
            ros=source.ros,
            tts=source.tts,
            pins=source.pins,
            width=source.width,
            ddr4=source.ddr4,
            mr=source.mr,
            tag=source.tag,
        )
        self.book = book
        self.timeline = timeline
        self.relative_t: float | QickParam = source.t
        self.relative_width: float | QickParam | None = source.width
        self.event_end = EventEnd(0.0, 0.0)
        self.runtime_start: RuntimeEnd | None = None

    def preprocess(self, prog) -> None:
        origin, offset = _placement(prog, self.book, self.timeline, self.relative_t)
        if self.relative_width is not None:
            self.width = placement_time(prog, self.relative_width)
        if isinstance(origin, RuntimeEnd):
            start = self.book.math.add(origin, offset)
            self.runtime_start = start
            self.book.math.event_time(start, 0.0)
            # Native implicit timing consumes the s14 we just scheduled. QICK
            # still resolves width, routes and counts, but owns no ADC timestamp.
            self.t = None
        else:
            start = self.t = origin + offset
        for ch in self.ros or ():
            self.book.check_adc(prog, self.timeline, ch, start)
        super().preprocess(prog)
        width = self.get_time_param("width")
        if isinstance(start, RuntimeEnd):
            end = self.book.math.add(start, width)
            for ch in self.ros:
                self._publish_window(prog, ch, start)
        else:
            start = self.get_time_param("t")
            origin, offset = 0.0, start
            end = (
                align_end(prog, add_unrounded_us(start, width))
                if adds_unrounded(start, width)
                else self.book.math.add(start, width)
            )
        if adds_unrounded(offset, width):
            self.event_end = EventEnd(
                origin,
                add_unrounded_us(offset, width),
                static_cycles=_trigger_static_cycles(prog, offset, width),
            )
        else:
            self.event_end = EventEnd(end, 0.0)
        self.book.set_end(self.timeline, end)

    def _publish_window(self, prog, ch: int, start: RuntimeEnd) -> None:
        length = prog.ro_chs[ch]["length"] / prog.soccfg["readouts"][ch]["f_output"]
        # Source-backed tables follow native nearest conversion. A register
        # without that source must include the whole window in integer cycles.
        end = (
            start.table + length
            if start.table is not None
            else self.book.math.add(start, align_end(prog, length))
        )
        self.book.native_timestamp(prog, end, ro_ch=ch)
        self.book.channel_write(prog, ch, end, generator=False)
