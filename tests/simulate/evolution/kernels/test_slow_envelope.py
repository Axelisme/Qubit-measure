"""Full-Hamiltonian plateau channels against an independent dense Lindblad ODE."""

from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.simulate import routing
from zcu_tools.simulate.evolution import (
    Engine,
    EnvelopeSpec,
    ModelSource,
    SecularDrive,
    SecularModel,
)
from zcu_tools.simulate.evolution.kernel import (
    ApplyContext,
    KernelContext,
    SegmentTable,
)
from zcu_tools.simulate.evolution.kernels.slow_envelope import SlowEnvelopeKernel
from zcu_tools.simulate.evolution.workplan import WorkPlan

from .._engine import batch, run, track
from ..contract.accuracy_cases import coherent_source, drive_track, timeline
from ..contract.kernel_suite import KernelCase, reference, synthetic_model


def plateau_case(frequency: float, *, segments: int = 20) -> KernelCase:
    """21-level weak-drive fixture with both relaxation and pure dephasing."""
    model = synthetic_model(21)
    model = replace(
        model,
        drives=tuple(
            replace(
                drive,
                in_phase_ghz=drive.in_phase_ghz * 0.02,
                quadrature_ghz=drive.quadrature_ghz * 0.02,
            )
            for drive in model.drives
        ),
        rates_per_ns=model.rates_per_ns * 1e-3,
        dephasing_per_ns=model.dephasing_per_ns * 1e-3,
    )
    initial = np.diag(np.r_[0.8, 0.15, 0.05, np.zeros(18)]).astype(complex)
    source = ModelSource(
        initial, lambda level: model, slow_envelope_segments_per_period=segments
    )
    table = SegmentTable(
        timeline=np.array([0]),
        start_ns=np.array([17.0]),
        duration_ns=np.array([50.0]),
        level=np.zeros((1, 1), dtype=np.int64),
        tones=np.ones(1, dtype=np.int64),
        tone_port=np.zeros((1, 1), dtype=np.int64),
        tone_frequency_ghz=np.array([[frequency]]),
        tone_amplitude=np.array([[0.2]]),
        tone_theta_rad=np.array([[1.1]]),
        tone_envelope=np.zeros((1, 1), dtype=np.int64),
        tone_envelope_offset_ns=np.zeros((1, 1)),
        envelopes=(EnvelopeSpec("constant"),),
    )
    return KernelCase(SlowEnvelopeKernel(), source, table, initial[None])


@pytest.mark.parametrize("frequency", [0.001, 0.003, 0.01, 0.029999, -0.01, 0.0])
def test_populations_match_dense_ode(frequency: float) -> None:
    case = plateau_case(frequency)
    rows = np.array([0])
    context = KernelContext(case.source, case.budget, WorkPlan())
    assert case.kernel.guard(case.table, rows, context).all()
    prepared = case.kernel.prepare(
        case.kernel.prepare_keys(case.table, rows, context), case.table, rows, context
    )
    actual = case.states.copy()
    case.kernel.apply(
        prepared, rows, case.table, rows, actual, ApplyContext(case.budget)
    )
    expected = reference(case, 0, case.states[0])
    error = np.max(np.abs(actual[0].diagonal().real - expected.diagonal().real))
    assert error <= 1e-3
    np.testing.assert_allclose(np.trace(actual[0]), 1.0, atol=1e-10)

    pulse = replace(
        track(1, EnvelopeSpec("constant"), duration=50.0),
        frequency_ghz=np.array([frequency]),
        amplitude=np.array([0.2]),
        phase_rad=np.array([1.1]),
    )
    timeline = replace(batch(1, duration=50.0), tracks=(pulse,))
    # Measure this channel's accuracy, independent of default DC pricing.
    result = run(Engine(1), case.source, (timeline,), families=("slow_envelope",))
    assert result.paths.segments_by_kernel == {"slow_envelope": 1}
    np.testing.assert_allclose(
        result.densities[0].diagonal().real, expected.diagonal().real, atol=1e-3, rtol=0
    )


def test_shared_dissipative_dc_uses_direct_integration() -> None:
    sweep = timeline(100, 100.0)
    pulse = replace(
        drive_track(sweep, EnvelopeSpec("constant"), frequency=0.0, gain=0.02),
        phase_rad=np.full(100, 0.17),
    )
    sweep = replace(sweep, tracks=(pulse,))
    # Inspect the route without evolving the 100 identical timelines.
    with (
        closing(coherent_source(synthetic_model(32))) as src,
        closing(Engine(1)) as engine,
    ):
        result = routing.inspect_dispatch(engine, src, (sweep,))
    assert {row.family for row in result.rows} == {"dop853"}


def test_segment_policy_refines_the_channel_and_changes_prepare_identity() -> None:
    coarse = plateau_case(0.01, segments=1)
    fine = plateau_case(0.01, segments=200)
    rows = np.array([0])
    results, keys = [], []
    for case in (coarse, fine):
        context = KernelContext(case.source, case.budget, WorkPlan())
        key = case.kernel.prepare_keys(case.table, rows, context)
        keys.append(key)
        prepared = case.kernel.prepare(key, case.table, rows, context)
        state = case.states.copy()
        case.kernel.apply(
            prepared, rows, case.table, rows, state, ApplyContext(case.budget)
        )
        results.append(state[0].diagonal().real)
    expected = reference(fine, 0, fine.states[0]).diagonal().real
    assert keys[0][0] != keys[1][0]
    assert np.max(np.abs(results[1] - expected)) < np.max(np.abs(results[0] - expected))


def _strong_carrier_case(*, grouped: bool, origin_rad: float = 0.0) -> KernelCase:
    duration, frequency, phase = 40.0, 0.003, 0.37
    # H/h = 0.1 * cos(theta) X on the driven qubit. Changing the origin
    # rewrites the same drive as cos(theta - origin) X' + sin(...) Y'.
    drive = np.asarray(0.1 * np.kron([[0, 1], [1, 0]], np.eye(2)), dtype=complex)
    rates = np.zeros((4, 4))
    if grouped:
        rates[1, 0] = rates[3, 2] = 0.015625
    model = SecularModel(
        (0,),
        "strong-carrier",
        np.zeros(4),
        np.eye(4, dtype=complex),
        (
            SecularDrive(
                "drive", np.cos(origin_rad) * drive, -np.sin(origin_rad) * drive
            ),
        ),
        rates,
        np.zeros_like(rates),
        coherence_groups=(((1, 0, 0.125 + 0j), (3, 2, 0.125 + 0j)),) if grouped else (),
    )
    initial = np.diag([1, 0, 0, 0]).astype(complex)
    table = SegmentTable(
        timeline=np.array([0]),
        start_ns=np.array([0.0]),
        duration_ns=np.array([duration]),
        level=np.zeros((1, 1), dtype=np.int64),
        tones=np.ones(1, dtype=np.int64),
        tone_port=np.zeros((1, 1), dtype=np.int64),
        tone_frequency_ghz=np.array([[frequency]]),
        tone_amplitude=np.array([[1.0]]),
        tone_theta_rad=np.array([[phase - origin_rad]]),
        tone_envelope=np.zeros((1, 1), dtype=np.int64),
        tone_envelope_offset_ns=np.zeros((1, 1)),
        envelopes=(EnvelopeSpec("constant"),),
    )
    return KernelCase(
        SlowEnvelopeKernel(),
        ModelSource(initial, lambda _: model),
        table,
        initial[None],
    )


def test_grouped_carrier_grid_capacity_is_independent_of_clock_origin() -> None:
    sizes = []
    rows = np.array([0])
    for origin in (0.0, np.pi / 4):
        case = _strong_carrier_case(grouped=True, origin_rad=origin)
        with closing(case.source), closing(WorkPlan()) as plan:
            context = KernelContext(case.source, case.budget, plan)
            keys = case.kernel.prepare_keys(case.table, rows, context)
            sizes.append(case.kernel.prepare(keys, case.table, rows, context).nbytes)
    # The bath shape is fixed. Only the number of stored unitaries can
    # change the resident size for this pulse at a different clock origin.
    assert sizes[0] == sizes[1]


def test_bath_free_carrier_uses_the_original_midpoint_grid() -> None:
    case = _strong_carrier_case(grouped=False)
    rows = np.array([0])
    state = case.states.copy()
    with closing(case.source), closing(WorkPlan()) as plan:
        context = KernelContext(case.source, case.budget, plan)
        keys = case.kernel.prepare_keys(case.table, rows, context)
        prepared = case.kernel.prepare(keys, case.table, rows, context)
        case.kernel.apply(
            prepared, rows, case.table, rows, state, ApplyContext(case.budget)
        )
    # At 3 MHz for 40 ns, the default 20 subdivisions per period give
    # three equal holds. Here the Hamiltonians commute, so only the sum
    # of their pulse areas matters.
    dt = 40.0 / 3
    midpoints = dt * np.array([0.5, 1.5, 2.5])
    area = 2 * np.pi * 0.1 * dt * np.cos(0.37 + 2 * np.pi * 0.003 * midpoints).sum()
    np.testing.assert_allclose(state[0, 2, 2], np.sin(area) ** 2, rtol=0, atol=1e-12)


def test_guard_rejects_a_table_without_carrier_columns() -> None:
    case = plateau_case(0.001)
    table = replace(
        case.table,
        tones=np.zeros(1, dtype=np.int64),
        **{
            name: getattr(case.table, name)[:, :0]
            for name in (
                "tone_port",
                "tone_frequency_ghz",
                "tone_amplitude",
                "tone_theta_rad",
                "tone_envelope",
                "tone_envelope_offset_ns",
            )
        },
    )
    context = KernelContext(case.source, case.budget, WorkPlan())
    assert not case.kernel.guard(table, np.array([0]), context).any()


@pytest.mark.parametrize("segments", [0, -1, True, 1.5])
def test_invalid_segment_policy_is_rejected(segments) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        ModelSource(
            np.eye(3, dtype=np.complex128) / 3,
            lambda level: synthetic_model(3),
            slow_envelope_segments_per_period=segments,
        )
