"""Synthetic engine batches and recording C5 collaborators shared by tests."""

from collections.abc import Collection, Generator
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from threading import Event

import numpy as np
from numpy.typing import NDArray
from zcu_tools.simulate import routing
from zcu_tools.simulate.evolution import (
    DriveTrack,
    Engine,
    EnvelopeSpec,
    FluxSchedule,
    ModelSource,
    TimelineBatch,
)
from zcu_tools.simulate.evolution._dispatch import populate_work_plan
from zcu_tools.simulate.evolution.kernel import (
    ApplyContext,
    GuardResult,
    KernelContext,
    Prepared,
    SegmentTable,
)
from zcu_tools.simulate.evolution.workplan import WorkPlan
from zcu_tools.simulate.routing import RoutingHistory

from .contract.kernel_suite import synthetic_model


def source(*, history: RoutingHistory | None = None) -> ModelSource:
    model = synthetic_model()
    return ModelSource(
        np.diag([0.2, 0.3, 0.5]).astype(complex),
        lambda level: replace(model, level=level),
        history=history,
    )


@contextmanager
def create_work_plan(table: SegmentTable, source: ModelSource) -> Generator[WorkPlan]:
    """Own complete cold facts for one direct kernel test scope."""
    with closing(WorkPlan(complete_table=table)) as plan:
        populate_work_plan(table, source, plan)
        yield plan


def batch(n: int = 12, *, duration: float = 3.0) -> TimelineBatch:
    return TimelineBatch(
        np.arange(n),
        (),
        FluxSchedule(np.arange(n + 1), np.zeros(n), np.zeros((n, 1), dtype=np.int64)),
        np.full(n, duration),
    )


def track(
    n: int, envelope: EnvelopeSpec, *, start: float = 0, duration: float = 3
) -> DriveTrack:
    return DriveTrack(
        "drive",
        np.full(n, start),
        np.full(n, duration),
        np.full(n, 0.1),
        np.zeros(n),
        np.ones(n),
        (envelope,),
        np.zeros(n, dtype=np.int64),
        np.ones(n, dtype=bool),
    )


def folded_origin_batch(
    initial: NDArray[np.complex128],
    envelope: EnvelopeSpec,
    duration: float,
    *,
    shift: float = 0.0,
    phase_only: bool = False,
    relative_phase: float = 0.0,
) -> TimelineBatch:
    """Describe proportional sampled lines over the same physical interval."""
    count = len(initial)
    frequency = 1.125
    # Keep all tested time coordinates nonnegative after translating the clock.
    start = 160.0 if phase_only else 160.0 - shift
    pulse = replace(
        track(count, envelope, start=start, duration=duration),
        port="a",
        frequency_ghz=np.full(count, frequency),
        phase_rad=np.full(count, 0.05 + 2 * np.pi * frequency * shift),
    )
    quadrature_envelope = EnvelopeSpec(
        "sampled", 1j * envelope.samples, envelope.sample_ns
    )
    other = replace(
        pulse,
        port="b",
        phase_rad=pulse.phase_rad + relative_phase - np.pi / 2,
        envelopes=(quadrature_envelope,),
    )
    return replace(
        batch(count),
        tracks=(pulse, other),
        start_ns=pulse.start_ns,
        initial_densities=initial,
        end_ns=pulse.start_ns + duration,
    )


@dataclass
class Payload:
    count: int

    @property
    def nbytes(self) -> int:
        return self.count * 16


class RecordingKernel:
    """Identity dynamics with public observations at the kernel boundary."""

    guard_builds = False

    def __init__(self, name: str, *, accepts: bool = True, cancel: Event | None = None):
        self.name = name
        self.accepts = accepts
        self.cancel = cancel
        self.preparations = 0
        self.calls: list[
            tuple[SegmentTable, NDArray[np.int64], NDArray[np.complex128]]
        ] = []

    def guard(self, table, rows, context: KernelContext):
        return np.full(len(rows), self.accepts)

    def prepare_keys(self, table, rows, context: KernelContext):
        keys = np.empty(
            len(rows), dtype=[("level", "i8", table.level.shape[1]), ("duration", "f8")]
        )
        keys["level"] = table.level[rows]
        keys["duration"] = table.duration_ns[rows]
        return keys

    def cost(self, table, rows):
        return np.ones(len(rows))

    def prepare(self, keys, table, rows, context: KernelContext):
        self.preparations += len(keys)
        return Payload(len(keys))

    def guard_prepared(self, table, rows, context: KernelContext) -> GuardResult | None:
        """Keep the ordinary guard path for this test collaborator."""
        source, budget = context.source, context.budget
        del table, rows, source, budget

    def bind_input(
        self, prepared, key_index, table, rows, source_initial, context: KernelContext
    ) -> Prepared | None:
        return None

    def apply(
        self, prepared: Prepared, key_index, table, rows, states, context: ApplyContext
    ):
        self.calls.append((table, rows.copy(), states.copy()))
        if self.cancel is not None:
            self.cancel.set()
        return np.zeros(len(rows), dtype=np.bool_)


class TimelineKernel(RecordingKernel):
    """Conservative timeline keys, optionally shared by equivalent copies."""

    def __init__(self, name, *, copies=1):
        super().__init__(name)
        self.copies = copies

    def prepare_keys(self, table, rows, context: KernelContext):
        return (table.timeline[rows] // self.copies).copy().view("V8")


def run(
    engine: Engine,
    src: ModelSource,
    batches: tuple[TimelineBatch, ...],
    *,
    families: Collection[str] | None = None,
):
    try:
        return routing.evolve(engine, src, batches, families=families, cancel=Event())
    finally:
        engine.close()
