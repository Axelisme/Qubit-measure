"""Hand-written table sweeps and the program built for each of their points."""

from collections.abc import Callable, Sequence
from dataclasses import replace

from zcu_tools.program.v2 import (
    MyProgramV2,
    TableParam,
    TimelineProgramV2,
    ir,
)
from zcu_tools.program.v2.modules.base import Module

from tests.program._profiles import TPROC_MHZ, load_soccfg
from tests.program.v2.wave_observations import (
    analyze,
    assert_scalar_shots,
    relative_shot,
)

# Eight parallel drives and the tone after them.
SOCCFG = load_soccfg(9, 1)


class Parallel(Module):
    """Start one named pulse per generator together, then add a post delay."""

    name = "parallel"

    def declare(self, prog: TimelineProgramV2) -> None:
        pass

    def lower(
        self, prog: TimelineProgramV2, *, timeline: str | None, tag: str | None
    ) -> None:
        for ch in (0, 1):
            prog.pulse(ch=ch, name=f"p{ch}", t=0, timeline=timeline)
        prog.timeline_inc(0.01, timeline=timeline)


class HandWritten(TimelineProgramV2):
    """Run one body over a three-point table sweep, or only at one of its points."""

    together = Parallel()

    def __init__(
        self,
        body: Callable[["HandWritten"], None],
        *,
        point: int | None = None,
        reps: int = 1,
    ):
        self._author = body
        self.point = point
        super().__init__(SOCCFG, reps=reps, initial_delay=0, relax_delay=1.0)

    def at_point(self, values: list[float]) -> float | TableParam:
        return TableParam("point", values) if self.point is None else values[self.point]

    def cycles(self, words: Sequence[int], later: int = 0) -> float | TableParam:
        return self.at_point([(word + later) / TPROC_MHZ for word in words])

    def _initialize(self, cfg: None) -> None:
        if self.point is None:
            self.add_loop("point", 3)
        self.declare(self.together)
        for ch in (0, 1):
            self.declare_gen(ch=ch, nqz=1)
        self.declare_readout(ch=0, length=1 / SOCCFG["readouts"][0]["f_output"])

    def _body(self, cfg: None) -> None:
        self._author(self)


def assert_written_points(
    body: Callable[[HandWritten], None], *, reps: int = 1
) -> None:
    """Every shot of body's table sweep matches the program built for its point."""
    scalar = [analyze(HandWritten(body, point=point)).shots[0] for point in range(3)]
    assert_scalar_shots(analyze(HandWritten(body, reps=reps)), scalar * reps)


class NativeLow(MyProgramV2):
    """A swept body on QICK's own time bookkeeping, over three points or at one."""

    def __init__(
        self, body: Callable[["NativeLow"], None], *, point: int | None = None
    ):
        self._author = body
        self.point = point
        super().__init__(SOCCFG, reps=2, initial_delay=0, relax_delay=1.0)

    def relative_shots(self) -> list[ir.ShotTiming]:
        """Return each shot counted from its own start, without its loop position."""
        layout = ir.TimingLayout.from_metadata(
            self.meta_infos, tuple(ir.TimingLoop(name, n) for name, n, *_ in self.loops)
        )
        timing = ir.CompiledTimingInput(
            self.prog_list,
            self.labels,
            layout,
            dmem=self.compile_datamem(),
            wmem=ir.compiled_wmem(self),
        )
        return [
            replace(relative_shot(shot), index=0, loop_indices=())
            for shot in ir.analyze_timing(timing).shots
        ]

    def first_gain(self) -> int:
        """Return the gain word of the first waveform played."""
        (words, *_) = [
            event.wave_words
            for event in self.relative_shots()[0].events
            if event.wave_words is not None
        ]
        return words[3]

    def at_point(self, values: list[float]) -> float | TableParam:
        return TableParam("point", values) if self.point is None else values[self.point]

    def cycles(self, words: Sequence[int], later: int = 0) -> float | TableParam:
        return self.at_point([(word + later) / TPROC_MHZ for word in words])

    def _initialize(self, cfg: None) -> None:
        if self.point is None:
            self.add_loop("point", 3)
        for ch in (0, 1):
            self.declare_gen(ch=ch, nqz=1)

    def _body(self, cfg: None) -> None:
        self.meta_macro("TIMING_BOUNDARY", "body_start")
        self._author(self)
        self.meta_macro("TIMING_BOUNDARY", "body_end")


def assert_native_points(body: Callable[[NativeLow], None]) -> None:
    # The first shot of a program also carries its start-up, so use the second.
    scalar = [NativeLow(body, point=point).relative_shots()[1] for point in range(3)]
    assert NativeLow(body).relative_shots() == scalar * 2
