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
                self.record_native(prog, tail.elapsed)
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
        self.book.generator_write(prog, self.ch, replace(finish, native=tail))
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


class TimelinePlacedConfig(ConfigReadout):
    def __repr__(self) -> str:
        # QICK eagerly formats macros even when debug logging is disabled.
        return f"{type(self).__name__}()"

    def __init__(self, book: TimelineBook, timeline: str, source: ConfigReadout):
        super().__init__(ch=source.ch, name=source.name, tag=source.tag)
        self.book = book
        self.timeline = timeline
        self.source = source
        self.relative_t: float | QickParam = source.t
        self.event_end = EventEnd(0.0, 0.0)
        self.runtime_start: RuntimeEnd | None = None

    def preprocess(self, prog) -> None:
        origin = self.book.end(self.timeline)
        if isinstance(origin, RuntimeEnd):
            start = self.book.math.event_time(
                origin, placement_time(prog, self.relative_t)
            )
            self.event_end = EventEnd(origin, placement_time(prog, self.relative_t))
            self.runtime_start = start
            self.source.t = self.book.math.preprocess_time(start)
            self.source.preprocess(prog)
            self.source.t_regs["t"] = "s_out_time"
            finish = self.book.math.add(origin, placement_time(prog, self.relative_t))
            self.book.set_end(self.timeline, self.book.math.maximum(0.0, finish))
            return
        self.source.t = origin + placement_time(prog, self.relative_t)
        self.source.preprocess(prog)
        self.event_end = EventEnd(0.0, self.source.get_time_param("t"))
        self.book.set_end(
            self.timeline, self.book.math.maximum(0.0, self.source.get_time_param("t"))
        )

    def translate(self, prog) -> None:
        self.source.translate(prog)

    def get_time_param(self, name: str) -> QickParam:
        if name == "t" and self.runtime_start is not None:
            return self.book.math.time_parameter(self.runtime_start)
        return self.source.get_time_param(name)

    def list_time_params(self) -> list[str]:
        return self.source.list_time_params()


class TimelineObservedTrigger(Trigger):
    """Retain native Trigger outputs, observing its quantized ADC tail evidence."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"

    def __init__(self, book: TimelineBook, source: Trigger):
        super().__init__(
            ros=source.ros,
            tts=source.tts,
            pins=source.pins,
            t=source.t,
            width=source.width,
            ddr4=source.ddr4,
            mr=source.mr,
            tag=source.tag,
        )
        self.book = book

    def preprocess(self, prog) -> None:
        super().preprocess(prog)
        if self.t_regs["t"] is None:
            self.book.unknown_native_adcs.update(self.ros)
            return
        actual_t = self.get_time_param("t")
        for ch in self.ros:
            length = prog.ro_chs[ch]["length"] / prog.soccfg["readouts"][ch]["f_output"]
            self.book.record_native(prog, ch, actual_t + length, generator=False)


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
        origin = self.book.end(self.timeline)
        if isinstance(self.relative_t, TableParam):
            origin = self.book.math.capture(origin)
        if self.relative_width is not None:
            self.width = placement_time(prog, self.relative_width)
        if isinstance(origin, RuntimeEnd):
            start = self.book.math.event_time(
                origin, placement_time(prog, self.relative_t)
            )
            for ch in self.ros or ():
                self.book.check_adc(prog, self.timeline, ch, start)
            self.runtime_start = start
            self.t = self.book.math.preprocess_time(start)
            super().preprocess(prog)
            self.t_regs["t"] = "s_out_time"
            duration = self.get_time_param("width")
            if not duration.is_sweep():
                duration = duration.start
            scheduled = self.book.math.add(
                origin, placement_time(prog, self.relative_t)
            )
            end = self.book.math.add(scheduled, duration)
            for ch in self.ros:
                length = (
                    prog.ro_chs[ch]["length"] / prog.soccfg["readouts"][ch]["f_output"]
                )
                table = scheduled.table
                if table is None:
                    ro_end = self.book.math.add(scheduled, align_end(prog, length))
                    self.book.runtime_ros[ch] = ro_end
                    self.book.record_native(prog, ch, ro_end, generator=False)
                else:
                    # This build-known table follows the scalar ADC timestamp
                    # rule; register-only origins still owe runtime ceil above.
                    ro_end = table + length
                    self.book.native_timestamp(prog, ro_end, ro_ch=ch)
                    self.book.runtime_ros[ch] = self.book.math.capture(ro_end)
                    self.book.record_native(prog, ch, ro_end, generator=False)
            offset = placement_time(prog, self.relative_t)
            self.event_end = EventEnd(
                origin,
                add_unrounded_us(offset, duration),
                static_cycles=_trigger_static_cycles(
                    prog, offset, self.get_time_param("width")
                ),
            )
            self.book.set_end(self.timeline, end)
            return
        self.t = origin + placement_time(prog, self.relative_t)
        for ch in self.ros or ():
            self.book.check_adc(prog, self.timeline, ch, self.t)
        super().preprocess(prog)
        actual_t = self.get_time_param("t")
        end: Time = actual_t + self.get_time_param("width")
        for ch in self.ros:
            length = prog.ro_chs[ch]["length"] / prog.soccfg["readouts"][ch]["f_output"]
            # QICK's timestamp uses the requested trigger time, not its rounded placement.
            ro_end = actual_t + length
            self.book.native_timestamp(prog, ro_end, ro_ch=ch)
            self.book.record_native(prog, ch, ro_end, generator=False)
        self.event_end = EventEnd(
            0.0,
            end,
            static_cycles=_trigger_static_cycles(
                prog, actual_t, self.get_time_param("width")
            ),
        )
        self.book.set_end(
            self.timeline,
            end if isinstance(end, RuntimeEnd) else align_end(prog, end),
        )
