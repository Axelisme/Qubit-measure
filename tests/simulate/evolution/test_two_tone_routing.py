"""Constant two-tone cost routing at the Engine/Kernel boundary."""

from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from zcu_tools.simulate import routing
from zcu_tools.simulate.evolution import (
    CaptureBuffer,
    Engine,
    EnvelopeSpec,
    ModelSource,
    NoValidKernel,
    TimelineBatch,
    read_capture_metadata,
    read_frozen_index,
    read_physical_input,
    read_scene_records,
)
from zcu_tools.simulate.evolution.kernel import GuardResult, KernelContext
from zcu_tools.simulate.evolution.kernels._floquet_plan import (
    FloquetAdmission,
    FloquetPlan,
)
from zcu_tools.simulate.evolution.kernels.dop853 import DOP853Kernel, DOP853Plan
from zcu_tools.simulate.evolution.kernels.floquet import FloquetKernel

from ._engine import RecordingKernel, batch, run, source, track
from .contract.kernel_suite import synthetic_model


class GuardRecorder(RecordingKernel):
    """Record guard attempts by duration; keep all dynamics as identity."""

    def __init__(self, name, attempts, *, accepts=True):
        super().__init__(name, accepts=accepts)
        self.attempts = attempts

    def guard(self, table, rows, context: KernelContext):
        self.attempts.extend((self.name, float(table.duration_ns[r])) for r in rows)
        return super().guard(table, rows, context)


def two_tone_batch(duration, gain, point):
    pulse = replace(
        track(1, EnvelopeSpec("constant"), duration=duration),
        frequency_ghz=np.array([0.5]),
        amplitude=np.array([gain]),
    )
    probe = replace(pulse, frequency_ghz=np.array([0.425]), amplitude=np.array([1e-4]))
    return replace(
        batch(1, duration=duration), points=np.array([point]), tracks=(pulse, probe)
    )


def route(batches, *, workers=1, chunks=1, reject=None):
    model = synthetic_model(16)
    src = ModelSource(np.diag([1.0] + [0.0] * 15).astype(complex), lambda level: model)
    attempts = []
    kernels = tuple(
        GuardRecorder(name, attempts, accepts=name != reject)
        for name in ("floquet", "dop853")
    )
    result = run(
        Engine(workers, chunks_per_worker=chunks, kernels=kernels), src, batches
    )
    return result, attempts


def test_two_point_stark_plateau_does_not_build_unused_floquet_frame() -> None:
    data = Path(__file__).resolve().parents[3] / "tools/data/family_pareto"
    entries = read_frozen_index(data / "frozen-real.index.json")
    (entry,) = (
        row for row in entries if row.name == "feature_floquet_integer_stark_plateau"
    )
    (record,) = read_scene_records(data / "scenes/v1-physical-v3", (entry,))
    case = read_physical_input(record.physical)

    with closing(case.source), closing(Engine(1, backend="cpu")) as engine:
        batch = case.batch.select_points([0, 16])
        result = routing.evolve(engine, case.source, (batch,), telemetry=True)

    assert result.paths.segments_by_kernel == {"dop853": 2}
    floquet = result.paths.routing.get("floquet")
    assert (0 if floquet is None else floquet.prepare_builds) == 0


@pytest.fixture
def cold_two_tone() -> Iterator[tuple[ModelSource, TimelineBatch, Engine]]:
    """Provide a weak-probe pair that benefits from sharing a cold frame."""
    model = synthetic_model(8)
    model = replace(
        model,
        rates_per_ns=np.zeros_like(model.rates_per_ns),
        dephasing_per_ns=np.zeros_like(model.dephasing_per_ns),
    )
    initial = np.diag([1.0] + [0.0] * 7).astype(np.complex128)
    timeline = two_tone_batch(370, 0.001, 0)
    stark, probe = timeline.tracks
    timeline = replace(
        timeline, tracks=(stark, replace(probe, amplitude=np.array([1e-8])))
    )
    with (
        closing(ModelSource(initial, lambda level: model)) as src,
        closing(
            Engine(1, kernels=(DOP853Kernel(), FloquetKernel()), backend="cpu")
        ) as engine,
    ):
        yield src, timeline, engine


@pytest.mark.parametrize("pin", ["dop853", "floquet"])
def test_cold_floquet_offer_counts_only_pins_that_can_share_preparation(
    cold_two_tone: tuple[ModelSource, TimelineBatch, Engine],
    pin: str,
    record_property: Callable[[str, object], None],
) -> None:
    src, automatic, engine = cold_two_tone
    stark, probe = automatic.tracks
    pinned = replace(
        automatic,
        points=np.array([1]),
        tracks=(stark, replace(probe, frequency_ghz=np.array([0.437]))),
    )
    capture = CaptureBuffer()
    result = routing.evolve(
        engine,
        src,
        (automatic, pinned),
        telemetry=True,
        capture=capture,
        routes={routing.RowKey(1, 1, 0): routing.Use(pin)},
    )
    (auto, pinned_record) = map(read_capture_metadata, capture.records)
    (auto_family,) = [row["family"] for row in auto["routes"] if row["family"]]
    (pinned_family,) = [
        row["family"] for row in pinned_record["routes"] if row["family"]
    ]
    floquet = result.paths.routing.get("floquet")
    builds = 0 if floquet is None else floquet.prepare_builds
    record_property("routes", repr((auto_family, pinned_family)))
    record_property("floquet_frame_builds", builds)
    assert (auto_family, pinned_family, builds) == (pin, pin, int(pin == "floquet"))


@pytest.mark.parametrize("independent", [False, True])
def test_cold_floquet_offer_shares_preparation_between_prefix_and_main(
    cold_two_tone: tuple[ModelSource, TimelineBatch, Engine],
    independent: bool,
    record_property: Callable[[str, object], None],
) -> None:
    src, same_frame, engine = cold_two_tone
    # Two points adopt the same prefix. Only one executes it. A separate
    # one-segment point with the same frame key does not adopt that prefix.
    stop = float(same_frame.end_ns[0])
    suffix = track(1, EnvelopeSpec("constant"), start=stop, duration=2)
    first = replace(
        same_frame,
        points=np.array([1]),
        end_ns=np.array([stop + 2]),
        tracks=(*same_frame.tracks, suffix),
    )
    second = replace(first, points=np.array([2]))
    batches = (same_frame, first, second) if independent else (first, second)
    capture = CaptureBuffer()
    result = routing.evolve(
        engine,
        src,
        batches,
        telemetry=True,
        capture=capture,
        routes={
            routing.RowKey(len(batches) - 2, 1, 1): routing.Use("dop853"),
            routing.RowKey(len(batches) - 1, 2, 1): routing.Use("dop853"),
        },
    )
    prefix = read_capture_metadata(capture.records[-2])
    (group,) = prefix["prefix_runs"]
    assert {row["point"] for row in group["adopters"]} == {1, 2}
    routes = [
        (row["point"], row["family"])
        for record in capture.records
        for row in read_capture_metadata(record)["routes"]
        if row["start_ns"] == 0 and row["family"]
    ]
    floquet = result.paths.routing.get("floquet")
    builds = 0 if floquet is None else floquet.prepare_builds
    record_property("routes", repr(routes))
    record_property("floquet_frame_builds", builds)
    assert (routes, builds) == (
        ([(0, "floquet"), (1, "floquet")], 1) if independent else ([(1, "dop853")], 0)
    )


def multitone_batch(shaped, *, count=1):
    envelope = (
        EnvelopeSpec("sampled", np.array([0.2, 1.0]), np.array([0.0, 20.0]))
        if shaped
        else EnvelopeSpec("constant")
    )
    pulse = track(count, envelope, duration=20.0)
    frequencies = (0.1, 0.3) if shaped else (0.1, 0.3, 0.5)
    return replace(
        batch(count, duration=20.0),
        tracks=tuple(
            replace(pulse, frequency_ghz=np.full(count, frequency))
            for frequency in frequencies
        ),
    )


@pytest.mark.parametrize("shaped", [False, True])
@pytest.mark.parametrize(
    ("optional", "accepts", "expected"),
    [
        ("multitone_gate", True, "multitone_gate"),
        ("multitone_gate", False, "dop853"),
        ("multitone_rwa", True, "multitone_rwa"),
        (None, True, "dop853"),
    ],
)
def test_multitone_optional_families_are_independent(
    shaped, optional, accepts, expected
):
    attempts = []
    kernels = [GuardRecorder("dop853", attempts)]
    if optional is not None:
        kernels.insert(0, GuardRecorder(optional, attempts, accepts=accepts))
    src = source()
    # Gate amortization is dispatch policy, so its injected guard needs a
    # cost-eligible sampled inventory. Constant three-tone rows still skip it.
    count = 4096 if shaped and optional == "multitone_gate" else 1
    gate_skipped = optional == "multitone_gate" and not shaped
    if gate_skipped:
        expected = "dop853"
    result = run(
        Engine(1, kernels=kernels), src, (multitone_batch(shaped, count=count),)
    )
    expected_attempts = [] if optional is None or gate_skipped else [(optional, 20.0)]
    if expected == "dop853":
        expected_attempts.append(("dop853", 20.0))
    assert list(dict.fromkeys(attempts)) == expected_attempts
    assert result.paths.segments_by_kernel == {expected: count}
    np.testing.assert_array_equal(
        result.densities,
        np.broadcast_to(src.initial_density, (count, *src.initial_density.shape)),
    )


@pytest.mark.parametrize(
    "optional",
    [(), ("multitone_gate",), ("multitone_rwa",), ("multitone_gate", "multitone_rwa")],
)
def test_multitone_missing_terminal_keeps_required_family_error(optional):
    attempts = []
    kernels = tuple(GuardRecorder(name, attempts, accepts=False) for name in optional)
    with (
        closing(Engine(1, kernels=kernels)) as engine,
        pytest.raises(
            RuntimeError,
            match=r"segment 0 \(timeline 0, start 0.0 ns\) requires kernel dop853",
        ),
    ):
        routing.evolve(engine, source(), (multitone_batch(False),), cancel=Event())


class PlannedFloquet(RecordingKernel):
    """Identity dynamics that require the guard's exact per-row decisions."""

    guard_builds = True

    def __init__(self):
        super().__init__("floquet")
        self.admissions = {}

    def guard_prepared(self, table, rows, context: KernelContext):
        admissions = {int(row): FloquetAdmission("modal") for row in rows}
        self.admissions.update(admissions)
        return GuardResult(np.ones(len(rows), dtype=bool), plan=FloquetPlan(admissions))

    def apply(self, prepared, key_index, table, rows, states, context):
        plan = context.plan
        assert isinstance(plan, FloquetPlan)
        for row in rows:
            assert row in plan.admissions, "local plans must retain shared admissions"
            assert plan.admissions[row] is self.admissions[row]
        assert {int(table.timeline[row]) for row in plan.admissions} == set(
            table.timeline[rows]
        ), "deferred dispatch must keep plans local to its timeline"
        return super().apply(prepared, key_index, table, rows, states, context)


class PlannedDirect(RecordingKernel):
    """Identity dynamics that require the dispatch's direct-solver plan."""

    def __init__(self):
        super().__init__("dop853")

    def apply(self, prepared, key_index, table, rows, states, context):
        assert isinstance(context.plan, DOP853Plan)
        assert np.all(context.plan.frame[rows] == "interaction")
        return super().apply(prepared, key_index, table, rows, states, context)


@pytest.mark.parametrize("workers", [1, 2])
def test_deferred_floquet_retains_shared_admissions_alongside_direct_plans(workers):
    n = 3
    constant = EnvelopeSpec("constant")
    shared = replace(
        track(n, constant, duration=512),
        frequency_ghz=np.full(n, 0.5),
        phase_rad=np.arange(n) * 0.1,
    )
    local = replace(
        shared, start_ns=np.full(n, 512.0), duration_ns=np.arange(n) + 513.0
    )
    direct = track(n, constant, start=1030, duration=1)
    timeline = replace(
        batch(n, duration=1031),
        tracks=(
            shared,
            replace(shared, frequency_ghz=np.full(n, 0.425)),
            local,
            replace(local, frequency_ghz=np.full(n, 0.425)),
            direct,
            replace(direct, frequency_ghz=np.full(n, 0.13)),
            replace(direct, frequency_ghz=np.full(n, 0.16)),
        ),
    )
    floquet, dop853 = PlannedFloquet(), PlannedDirect()
    result = run(
        Engine(workers, kernels=(floquet, dop853, RecordingKernel("t4"))),
        ModelSource(
            np.eye(16, dtype=np.complex128) / 16, lambda level: synthetic_model(16)
        ),
        (timeline,),
    )
    assert result.paths.segments_by_kernel["floquet"] == 2 * n
    assert result.paths.segments_by_kernel["dop853"] == n
    assert sum(len(rows) for _, rows, _ in floquet.calls) == 2 * n
    assert sum(len(rows) for _, rows, _ in dop853.calls) == n


@pytest.mark.parametrize(
    ("levels", "duration", "expected"),
    [(8, 512, "floquet"), (16, 5000, "dop853")],
)
def test_dimension_calibrated_two_tone_cost(levels, duration, expected):
    # Small models still pay ODE work; larger models must not pay a cubic
    # dimension charge on top of their already dimension-dependent bandwidth.
    model = synthetic_model(levels)
    attempts = []
    kernels = tuple(GuardRecorder(name, attempts) for name in ("floquet", "dop853"))
    with (
        closing(
            ModelSource(np.eye(levels, dtype=complex) / levels, lambda level: model)
        ) as src,
        closing(Engine(1, kernels=kernels)) as engine,
    ):
        result = routing.evolve(engine, src, (two_tone_batch(duration, 0.02, 0),))
    assert result.paths.segments_by_kernel == {expected: 1}
    assert attempts == [(expected, float(duration))]
    np.testing.assert_array_equal(result.densities[0], src.initial_density)


@pytest.mark.parametrize("workers", [1, 2])
def test_detuning_inventory_amortizes_floquet_certificates(workers: int) -> None:
    # The numerical collaborators accept both families. Only acquire-wide
    # pricing chooses the path; no guard result or coefficient is prescribed.
    timelines = []
    for point, detuning in enumerate(np.linspace(-0.008, 0.008, 11)):
        timeline = two_tone_batch(512, 0.2, point)
        strong, probe = timeline.tracks
        timelines.append(
            replace(
                timeline,
                tracks=(
                    strong,
                    replace(probe, frequency_ghz=np.array([0.425 + detuning])),
                ),
            )
        )
    result, _ = route(tuple(timelines), workers=workers)
    assert result.paths.segments_by_kernel == {"floquet": 11}


@pytest.mark.parametrize("families", [None, ("floquet",)])
def test_floquet_row_refusal_falls_back_only_to_allowed_families(
    families: tuple[str, ...] | None,
) -> None:
    class ShortFloquet(RecordingKernel):
        """Admit only short rows to isolate dispatch's per-row fallback."""

        def guard(self, table, rows, context):
            return table.duration_ns[rows] <= 512

    model = synthetic_model(16)
    timelines = (two_tone_batch(512, 0.5, 0), two_tone_batch(1024, 0.5, 1))
    kernels = (ShortFloquet("floquet"), RecordingKernel("dop853"))
    with (
        closing(
            ModelSource(np.eye(16, dtype=np.complex128) / 16, lambda level: model)
        ) as src,
        closing(Engine(1, kernels=kernels)) as engine,
    ):
        if families is not None:
            with pytest.raises(NoValidKernel, match=r"domain two.*points.*1.*segments"):
                routing.evolve(engine, src, timelines, families=families)
        else:
            result = routing.evolve(engine, src, timelines, families=families)
            assert result.paths.segments_by_kernel == {"floquet": 1, "dop853": 1}
            np.testing.assert_array_equal(result.densities[0], src.initial_density)
            np.testing.assert_array_equal(result.densities[1], src.initial_density)


def test_short_weak_direct_and_long_strong_floquet():
    result, attempts = route(
        (two_tone_batch(16, 0.02, 0), two_tone_batch(1024, 0.5, 1))
    )
    assert result.paths.segments_by_kernel == {"dop853": 1, "floquet": 1}
    assert sorted(attempts) == [("dop853", 16.0), ("floquet", 1024.0)]


def test_cheaper_guard_rejection_tries_other_two_tone_family():
    # Both orders retain numerical admission. A failed guard is not acceptance.
    result, attempts = route((two_tone_batch(16, 0.02, 0),), reject="dop853")
    assert attempts == [("dop853", 16.0), ("floquet", 16.0)]
    assert result.paths.segments_by_kernel == {"floquet": 1}
    result, attempts = route((two_tone_batch(1024, 0.5, 0),), reject="floquet")
    assert attempts == [("floquet", 1024.0), ("dop853", 1024.0)]
    assert result.paths.segments_by_kernel == {"dop853": 1}


@pytest.mark.parametrize(
    ("workers", "chunks", "reverse"), [(1, 1, False), (2, 7, True), (2, 3, False)]
)
def test_two_tone_cost_order_independent_of_workers_chunks_and_row_order(
    workers, chunks, reverse
):
    batches = tuple(
        two_tone_batch(16 if i % 2 == 0 else 512, 0.02 if i % 2 == 0 else 0.5, i)
        for i in range(8)
    )
    result, attempts = route(
        batches[::-1] if reverse else batches, workers=workers, chunks=chunks
    )
    assert result.paths.segments_by_kernel == {"dop853": 4, "floquet": 4}
    assert sorted(attempts) == [("dop853", 16.0)] * 4 + [("floquet", 512.0)] * 4


@pytest.mark.parametrize("workers", [1, 2])
def test_balanced_strong_distinct_ports_charge_cold_guard_work(workers):
    model = synthetic_model(16)
    drive = replace(
        model.drives[0],
        in_phase_ghz=model.drives[0].in_phase_ghz * 0.1,
        quadrature_ghz=model.drives[0].quadrature_ghz * 0.1,
    )
    model = replace(model, drives=(drive, replace(drive, name="other")))
    src = ModelSource(np.eye(16, dtype=np.complex128) / 16, lambda level: model)
    timelines = []
    for point in range(11):
        timeline = two_tone_batch(512, 0.2, point)
        strong, probe = timeline.tracks
        timelines.append(
            replace(
                timeline,
                tracks=(
                    strong,
                    replace(
                        probe,
                        port="other",
                        amplitude=np.array([0.2]),
                        frequency_ghz=np.array([0.424 + 0.0002 * point]),
                    ),
                ),
            )
        )
    attempts = []
    kernels = tuple(GuardRecorder(name, attempts) for name in ("floquet", "dop853"))
    result = run(Engine(workers, kernels=kernels), src, tuple(timelines))
    assert result.paths.segments_by_kernel == {"dop853": 11}
    assert attempts == [("dop853", 512.0)] * 11
