"""Acquire-wide covariant single-tone gates and phase-independent reuse."""

from contextlib import closing
from dataclasses import replace
from threading import Event

import numpy as np
import pytest
import scipy.integrate
from zcu_tools.simulate import routing
from zcu_tools.simulate.evolution import (
    CaptureBuffer,
    DriveTrack,
    Engine,
    EnvelopeSpec,
    FluxExpansion,
    FluxSchedule,
    FluxWaveform,
    ModelSource,
    SecularDrive,
    SecularModel,
    SegmentShift,
    TimelineBatch,
    read_capture_metadata,
    segment_spans,
)
from zcu_tools.simulate.evolution.kernel import (
    ApplyContext,
    KernelContext,
    SegmentTable,
)
from zcu_tools.simulate.evolution.kernels import REGISTRY
from zcu_tools.simulate.evolution.kernels._gate_split import split_difference
from zcu_tools.simulate.evolution.kernels._rwa_gate import GatePrepared
from zcu_tools.simulate.evolution.kernels._secular import cached_secular_bath
from zcu_tools.simulate.evolution.workplan import WorkPlan
from zcu_tools.simulate.routing import RoutingHistory

from tests.simulate.evolution.contract.kernel_suite import KernelCase, reference


def source(history: RoutingHistory | None = None, identity: str = "single-gate"):
    x = np.array([[0, 0.002, 0], [0.002, 0, 0.001], [0, 0.001, 0]], complex)
    model = SecularModel(
        (0,),
        identity,
        np.array([0.0, 0.6, 1.3]),
        np.eye(3, dtype=complex),
        (SecularDrive("drive", x, np.zeros_like(x)),),
        np.array([[0, 1e-5, 0], [0, 0, 2e-5], [0, 0, 0]]),
        (np.ones((3, 3)) - np.eye(3)) * 1e-5,
    )
    v = np.array([1, 1j, 0.3], complex)
    v /= np.linalg.norm(v)
    return ModelSource(
        np.outer(v, v.conj()),
        lambda level: replace(model, level=level),
        history=history,
    )


def envelope():
    times = np.linspace(0, 128, 129)
    return EnvelopeSpec(
        "sampled", np.exp(-0.5 * ((times - 64) / 32) ** 2).astype(complex), times
    )


def batch(count, phase=0.0):
    track = DriveTrack(
        "drive",
        np.arange(count, dtype=float) * 3.125,
        np.full(count, 128.0),
        np.full(count, 0.6),
        np.linspace(-1, 2, count) + phase,
        np.full(count, 0.08),
        (envelope(),),
        np.zeros(count, dtype=np.int64),
        np.ones(count, dtype=bool),
    )
    return TimelineBatch(
        np.arange(count),
        (track,),
        FluxSchedule(
            np.arange(count + 1), np.zeros(count), np.zeros((count, 1), dtype=np.int64)
        ),
        track.start_ns + 128.0,
    )


def test_nonfinite_split_difference_is_a_numerical_failure() -> None:
    with closing(source()) as model_source:
        model = model_source.model((0,))
        bath = cached_secular_bath(model_source, model.level)
        coarse, fine = bath.lab_step(model, 0.5), bath.lab_step(model, 0.25)
    # Valid model inputs cannot inject a corrupt propagator into the split trial.
    unitaries = np.tile(np.eye(3, dtype=complex), (2, 1, 1))
    unitaries[0, 0, 0] = np.nan
    with pytest.raises(RuntimeError, match="nonfinite.*split|split.*nonfinite"):
        split_difference(unitaries, np.zeros((3, 3)), np.zeros(3), coarse, fine)


def test_inventory_amortizes_once_but_small_inventory_stays_sambe_even_when_warm(
    monkeypatch,
):
    calls = []
    original = scipy.integrate.solve_ivp

    def observed(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(scipy.integrate, "solve_ivp", observed)
    with closing(Engine(1)) as engine:
        cold_small = routing.evolve(
            engine, source(), (batch(2),), cancel=Event(), telemetry=True
        )
        assert cold_small.paths.segments_by_kernel.get("shaped_sambe") == 2
        assert "single_tone_gate" not in cold_small.paths.routing
        for phase in (0.0, 0.713):
            result = routing.evolve(
                engine, source(), (batch(1024, phase),), cancel=Event()
            )
            assert result.paths.segments_by_kernel.get("single_tone_gate") == 1024
        assert len(calls) == 0, "single-tone cold builds stay in compiled integration"
        warm_small = routing.evolve(
            engine, source(), (batch(2, 0.713),), cancel=Event()
        )
        assert (
            warm_small.paths.segments_by_kernel == cold_small.paths.segments_by_kernel
        )


def test_large_evolve_does_not_change_later_small_route_or_reuse():
    src = source()
    with closing(Engine(1)) as engine:
        small = batch(2)
        cold = routing.evolve(engine, src, (small,), cancel=Event())
        assert cold.paths.segments_by_kernel.get("shaped_sambe") == 2
        routing.evolve(engine, src, (batch(160),), cancel=Event())
        later = routing.evolve(engine, src, (small,), cancel=Event())
        assert later.paths.segments_by_kernel == cold.paths.segments_by_kernel
        assert routing.reuse(src, cold.routing_facts)
        np.testing.assert_array_equal(later.densities, cold.densities)


@pytest.mark.parametrize("missing", ["shaped_sambe", "dop853"])
def test_incomplete_shaped_candidates_keep_full_gate_pricing(missing: str) -> None:
    kernels = tuple(kernel for kernel in REGISTRY if kernel.name != missing)
    with closing(source()) as src, closing(Engine(1, kernels=kernels)) as engine:
        result = routing.evolve(engine, src, (batch(2),), telemetry=True)

    assert "single_tone_gate" in result.paths.routing


def selected_routes(capture: CaptureBuffer) -> list[tuple[int | None, int, int, str]]:
    """Return actual per-segment decisions for a nonempty single-batch capture."""
    (record,) = capture.records
    routes = [
        (row["prefix_run"], row["point"], row["segment"], row["family"])
        for row in read_capture_metadata(record)["routes"]
        if row["family"] is not None
    ]
    assert routes
    return routes


def test_multiple_unprofitable_keys_skip_quotes_without_changing_dispatch() -> None:
    timeline = batch(3)
    track = replace(timeline.tracks[0], amplitude=np.array([0.08, 0.07, 0.06]))
    sweep = (replace(timeline, tracks=(track,)),)
    full_capture, filtered_capture = CaptureBuffer(), CaptureBuffer()
    with closing(source()) as src, closing(Engine(1, backend="cpu")) as engine:
        # An explicit allowlist keeps full pricing, even with all families enabled.
        families = {k.name for k in REGISTRY}
        exact = routing.evolve(
            engine, src, sweep, families=families, telemetry=True, capture=full_capture
        )
        full_query = routing.inspect_dispatch(engine, src, sweep, families=families)
        result = routing.evolve(
            engine, src, sweep, telemetry=True, capture=filtered_capture
        )
        query = routing.inspect_dispatch(engine, src, sweep)

    assert "single_tone_gate" in exact.paths.routing
    assert "single_tone_gate" not in result.paths.routing
    assert result.paths.segments_by_kernel == exact.paths.segments_by_kernel
    assert result.paths.segments_by_kernel["shaped_sambe"] == 3
    assert [row.family for row in query.rows] == [row.family for row in full_query.rows]
    assert selected_routes(filtered_capture) == selected_routes(full_capture)
    assert result.densities.tobytes() == exact.densities.tobytes()


@pytest.mark.parametrize("uses", [2, 32, 64, 160])
def test_mixed_key_pricing_matches_full_quotes_across_break_even(uses: int) -> None:
    timeline = batch(uses + 1)
    gains = timeline.tracks[0].amplitude.copy()
    gains[-1] = 0.07
    sweep = (replace(timeline, tracks=(replace(timeline.tracks[0], amplitude=gains),)),)
    full_capture, filtered_capture = CaptureBuffer(), CaptureBuffer()
    with closing(source()) as src, closing(Engine(1, backend="cpu")) as engine:
        exact = routing.evolve(
            engine,
            src,
            sweep,
            families={k.name for k in REGISTRY},
            capture=full_capture,
        )
        result = routing.evolve(engine, src, sweep, capture=filtered_capture)

    assert result.paths.segments_by_kernel == exact.paths.segments_by_kernel
    assert selected_routes(filtered_capture) == selected_routes(full_capture)
    assert result.densities.tobytes() == exact.densities.tobytes()
    if uses == 160:
        assert result.paths.segments_by_kernel["single_tone_gate"] == uses
        assert result.paths.segments_by_kernel["shaped_sambe"] == 1


def test_mixed_flux_keeps_the_exact_quote_for_a_shared_gate_key() -> None:
    # The two drives share a key and a quantized level, but only one has flat flux.
    timeline = batch(2)
    waveform = FluxWaveform(
        np.array([0, 2, 4]),
        np.array([0.0, timeline.end_ns[0], 0.0, timeline.end_ns[1]]),
        np.array([[0.0], [0.0], [0.0], [0.001]]),
    )
    with closing(source()) as fixed, closing(Engine(1, backend="cpu")) as engine:
        expansion = FluxExpansion(
            np.diag(fixed.model((0,)).energies_ghz).astype(complex), ()
        )
        with closing(ModelSource(fixed.initial_density, fixed.model, expansion)) as src:
            result = routing.evolve(
                engine,
                src,
                (replace(timeline, flux_waveform=waveform),),
                telemetry=True,
            )

    assert result.paths.segments_by_kernel.get("single_tone_gate", 0) == 0
    assert "single_tone_gate" in result.paths.routing


def test_dispatch_query_preserves_later_small_acquire_route_and_density():
    """Inspecting a profitable gate must not amortize another acquire's build."""
    large, small = batch(160), batch(2)
    with (
        closing(source()) as inspected,
        closing(source()) as large_reference,
        closing(source()) as small_reference,
        closing(Engine(1)) as engine,
    ):
        query = routing.inspect_dispatch(engine, inspected, (large,))
        evolved_large = routing.evolve(
            engine, large_reference, (large,), telemetry=True
        )
        evolved_small = routing.evolve(
            engine, small_reference, (small,), telemetry=True
        )
        after_query = routing.evolve(engine, inspected, (small,), telemetry=True)

    assert sum(row.family == "single_tone_gate" for row in query.rows) == 160
    for family, count in evolved_large.paths.segments_by_kernel.items():
        assert sum(row.family == family for row in query.rows) == count
    assert evolved_small.paths.segments_by_kernel.get("shaped_sambe") == 2
    assert (
        after_query.paths.segments_by_kernel == evolved_small.paths.segments_by_kernel
    )
    np.testing.assert_allclose(
        after_query.densities, evolved_small.densities, atol=1e-14
    )


def test_borrowed_history_cannot_amortize_a_gate_after_source_close():
    history = RoutingHistory()
    first = source(history)
    with closing(Engine(1)) as engine:
        cold = routing.evolve(engine, first, (batch(2),))
        assert cold.paths.segments_by_kernel.get("shaped_sambe") == 2
        routing.evolve(engine, first, (batch(160),))
        first.close()
        later = routing.evolve(engine, source(history), (batch(2),))
        assert later.paths.segments_by_kernel.get("shaped_sambe") == 2


@pytest.mark.parametrize("driven", [False, True])
def test_clear_invalidates_retained_preparation_until_evolved_again(driven):
    history = RoutingHistory()
    src = source(history)
    small = batch(2)
    if not driven:
        small = replace(small, tracks=())
    with closing(Engine(1)) as engine:
        before = routing.evolve(engine, src, (small,))
        assert routing.reuse(src, before.routing_facts)
        history.clear()
        assert not routing.reuse(src, before.routing_facts)
        assert not routing.reuse(src, before.routing_facts)
        after = routing.evolve(engine, src, (small,))
        assert routing.reuse(src, after.routing_facts)
        assert after.paths.segments_by_kernel == before.paths.segments_by_kernel
        np.testing.assert_array_equal(after.densities, before.densities)


@pytest.mark.parametrize("driven", [False, True])
def test_owned_source_close_invalidates_retained_preparation_until_evolved_again(
    driven,
):
    src = source()
    small = batch(2)
    if not driven:
        small = replace(small, tracks=())
    with closing(Engine(1)) as engine:
        before = routing.evolve(engine, src, (small,))
        assert routing.reuse(src, before.routing_facts)
        src.close()
        assert not routing.reuse(src, before.routing_facts)
        assert not routing.reuse(src, before.routing_facts)
        after = routing.evolve(engine, src, (small,))
        assert routing.reuse(src, after.routing_facts)
        assert after.paths.segments_by_kernel == before.paths.segments_by_kernel
        np.testing.assert_array_equal(after.densities, before.densities)


def test_clear_preserves_the_route_density_and_model_cache():
    history = RoutingHistory()
    src = source(history)
    small = batch(2)
    with closing(Engine(1)) as engine:
        cold = routing.evolve(engine, src, (small,))
        model = src.model((0,))
        initial = src.initial_density.copy()
        routing.evolve(engine, src, (batch(160),))
        warm = routing.evolve(engine, src, (small,))
        assert warm.paths.segments_by_kernel.get("shaped_sambe") == 2
        history.clear()
        history.clear()
        assert not routing.reuse(src, warm.routing_facts)
        reset = routing.evolve(engine, src, (small,))
        assert reset.paths.segments_by_kernel.get("shaped_sambe") == 2
        np.testing.assert_array_equal(reset.densities, cold.densities)
        np.testing.assert_array_equal(src.initial_density, initial)
        assert src.model((0,)) is model
        assert routing.reuse(src, reset.routing_facts)


def test_shifted_content_keeps_its_route_after_a_larger_evolve():
    src = source(RoutingHistory())

    def shifted(count):
        timeline = batch(count)
        correction = np.array([0.0, 0.0001, 0.0001])
        return replace(
            timeline,
            segment_shifts=tuple(
                tuple(
                    SegmentShift(a, b, correction, np.zeros((3, 3))) for a, b in spans
                )
                for spans in segment_spans(timeline)
            ),
        )

    with closing(Engine(1)) as engine:
        routing.evolve(engine, src, (batch(160),))
        warm = routing.evolve(engine, src, (batch(2),))
        assert warm.paths.segments_by_kernel.get("shaped_sambe") == 2
        cold_shifted = routing.evolve(engine, src, (shifted(2),))
        assert cold_shifted.paths.segments_by_kernel.get("shaped_sambe") == 2
        assert routing.reuse(src, cold_shifted.routing_facts)
        routing.evolve(engine, src, (shifted(160),))
        assert routing.reuse(src, cold_shifted.routing_facts)
        later = routing.evolve(engine, src, (shifted(2),))
        assert later.paths.segments_by_kernel.get("shaped_sambe") == 2
        assert routing.reuse(src, later.routing_facts)
        np.testing.assert_allclose(later.densities, cold_shifted.densities, atol=2e-3)


def test_source_acquire_order_has_same_routes_with_and_without_cache_retention():
    routes = []
    for retain in (True, False):
        src = source()
        run = []
        with closing(Engine(1)) as persistent:
            for count, phase in ((160, 0.0), (2, 0.713), (2, 0.0)):
                if retain:
                    result = routing.evolve(
                        persistent, src, (batch(count, phase),), cancel=Event()
                    )
                else:
                    # Replacing the Engine releases both caches, not source history.
                    with closing(Engine(1)) as empty:
                        result = routing.evolve(
                            empty, src, (batch(count, phase),), cancel=Event()
                        )
                run.append(result.paths.segments_by_kernel)
                family = "single_tone_gate" if count == 160 else "shaped_sambe"
                assert result.paths.segments_by_kernel.get(family) == count
        routes.append(run)
    assert routes[0] == routes[1]


def test_compiled_cold_cost_admits_reference_inventory_but_not_small_inventory():
    with closing(Engine(1)) as engine:
        for phase in (0.0, 0.713):
            reference = routing.evolve(
                engine, source(), (batch(160, phase),), cancel=Event()
            )
            assert reference.paths.segments_by_kernel.get("single_tone_gate") == 160
            small = routing.evolve(engine, source(), (batch(2, phase),), cancel=Event())
            assert small.paths.segments_by_kernel.get("shaped_sambe") == 2


@pytest.mark.parametrize("frequency", [0.6, -0.6])
def test_covariance_preserves_complex_density_for_sliced_support_and_key_domains(
    frequency,
):
    kernel = next((k for k in REGISTRY if k.name == "single_tone_gate"), None)
    assert kernel is not None, "single-tone RWA gates need a named numerical family"
    # Different starts and theta share one sliced gate; final sample hold is legal.
    table = SegmentTable(
        timeline=np.arange(3),
        start_ns=np.array([0.0, 3.125, 71.0]),
        duration_ns=np.full(3, 126.0),
        level=np.zeros((3, 1), dtype=np.int64),
        tones=np.ones(3, dtype=np.int64),
        tone_port=np.zeros((3, 1), dtype=np.int64),
        tone_frequency_ghz=np.full((3, 1), frequency),
        tone_amplitude=np.full((3, 1), 0.08),
        tone_theta_rad=np.array([[0.0], [0.713], [-1.2]]),
        tone_envelope=np.zeros((3, 1), dtype=np.int64),
        tone_envelope_offset_ns=np.full((3, 1), 4.0),
        envelopes=(envelope(),),
    )
    rows = np.arange(3)
    src = source()
    context = KernelContext(src, 1e-3, WorkPlan())
    assert kernel.guard(table, rows, context).all()
    keys = kernel.prepare_keys(table, rows, context)
    assert len(np.unique(keys)) == 1
    prepared = kernel.prepare(keys[:1], table, rows[:1], context)
    states = np.repeat(src.initial_density[None], 3, axis=0)
    kernel.apply(
        prepared, np.zeros(3, dtype=np.int64), table, rows, states, ApplyContext(1e-3)
    )
    direct = next(k for k in REGISTRY if k.name == "dop853")
    from zcu_tools.simulate.evolution.kernels.dop853 import DOP853Plan

    direct_keys = direct.prepare_keys(table, rows, context)
    reference = np.repeat(src.initial_density[None], 3, axis=0)
    direct.apply(
        direct.prepare(direct_keys, table, rows, context),
        rows,
        table,
        rows,
        reference,
        ApplyContext(
            1e-3, DOP853Plan(np.full(3, "lab"), np.full(3, -1, dtype=np.int64))
        ),
    )
    assert np.max(np.abs(states - reference)) < 1e-2
    for field in (
        "duration_ns",
        "tone_envelope_offset_ns",
        "tone_amplitude",
        "tone_frequency_ghz",
    ):
        values = getattr(table, field).copy()
        values[0] += 0.001
        changed = kernel.prepare_keys(replace(table, **{field: values}), rows, context)
        assert changed[0] != keys[0]
    assert not kernel.guard(table, rows, replace(context, budget=1e-4)).any()


@pytest.mark.parametrize("frequency", [0.6, -0.6])
def test_compiled_four_unitaries_match_scipy_at_sliced_absolute_intervals(
    frequency, monkeypatch
):
    from zcu_tools.simulate.evolution.kernels._rwa_fourier import (
        interaction_hamiltonian,
    )
    from zcu_tools.simulate.evolution.kernels._rwa_numeric import rwa_coefficients

    kernel = next(k for k in REGISTRY if k.name == "single_tone_gate")
    table = SegmentTable(
        timeline=np.array([0]),
        start_ns=np.array([37.0]),
        duration_ns=np.array([126.0]),
        level=np.zeros((1, 1), dtype=np.int64),
        tones=np.ones(1, dtype=np.int64),
        tone_port=np.zeros((1, 1), dtype=np.int64),
        tone_frequency_ghz=np.array([[frequency]]),
        tone_amplitude=np.array([[0.08]]),
        tone_theta_rad=np.array([[0.713]]),
        tone_envelope=np.zeros((1, 1), dtype=np.int64),
        tone_envelope_offset_ns=np.array([[4.0]]),
        envelopes=(envelope(),),
    )
    src = source()
    rows = np.array([0])
    with closing(WorkPlan()) as plan:
        context = KernelContext(src, 1e-3, plan)
        keys = kernel.prepare_keys(table, rows, context)
        calls = []
        solve = scipy.integrate.solve_ivp

        def observed(*args, **kwargs):
            calls.append(1)
            return solve(*args, **kwargs)

        monkeypatch.setattr(scipy.integrate, "solve_ivp", observed)
        prepared = kernel.prepare(keys, table, rows, context)
        assert isinstance(prepared, GatePrepared)
        model = src.model((0,))
        coefficients = rwa_coefficients(model, (0,), (frequency,))
        energy = model.energies_ghz + prepared.charges[0, :, 0] * frequency
        energy -= energy[0]
        env = table.envelopes[0]

        def rhs(time, state):
            amplitude = 0.08 * np.interp(time + 4, env.sample_ns, env.samples)
            h = interaction_hamiltonian(
                time, energy, coefficients, np.array([amplitude])
            )
            return (-2j * np.pi * h @ state.reshape(3, 3)).ravel()

        reference = []
        boundaries = np.linspace(0, 126, 5)
        for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
            result = solve(
                rhs,
                (start, end),
                np.eye(3, dtype=complex).ravel(),
                method="DOP853",
                rtol=1e-9,
                atol=1e-11,
                max_step=4.0,
            )
            assert result.success
            endpoint = result.y[:, -1].reshape(3, 3)
            endpoint *= np.exp(-2j * np.pi * energy * end)[:, None]
            endpoint *= np.exp(2j * np.pi * energy * start)[None, :]
            reference.append(endpoint)
        np.testing.assert_allclose(prepared.unitaries[0], reference, atol=1e-7, rtol=0)
        assert not calls, "single-tone preparation must use the compiled builder"


@pytest.mark.parametrize("frequency", [0.6, -0.6])
def test_admission_keeps_row_flux_and_budget_outside_covariant_equivalence(frequency):
    kernel = next(k for k in REGISTRY if k.name == "single_tone_gate")
    # All rows share a playback key, but only timelines 0 and 2 have fixed flux.
    table = SegmentTable(
        np.arange(3),
        np.array([0.0, 3.125, 71.0]),
        np.full(3, 126.0),
        np.zeros((3, 1), dtype=np.int64),
        np.ones(3, dtype=np.int64),
        np.zeros((3, 1), dtype=np.int64),
        np.full((3, 1), frequency),
        np.full((3, 1), 0.08),
        np.array([[0.0], [0.713], [-1.2]]),
        np.zeros((3, 1), dtype=np.int64),
        np.full((3, 1), 4.0),
        (envelope(),),
        FluxWaveform(
            np.arange(0, 7, 2),
            np.array([0.0, 200.0] * 3),
            np.array([[0.0], [0.0], [0.0], [0.001], [0.2], [0.2]]),
        ),
    )
    with closing(WorkPlan()) as plan:
        context = KernelContext(source(), 1e-3, plan)
        assert len(np.unique(kernel.prepare_keys(table, np.arange(3), context))) == 1
        for rows in (np.array([0, 1, 2]), np.array([1, 2, 0]), np.array([2, 0, 1])):
            np.testing.assert_array_equal(
                kernel.guard(table, rows, context), np.array([True, False, True])[rows]
            )
            assert not kernel.guard(table, rows, replace(context, budget=1e-4)).any()
        # Long held support refines the calibrated Strang estimate, not a veto.
        long = replace(table, duration_ns=np.full(3, 100_000.0))
        np.testing.assert_array_equal(
            kernel.guard(long, np.arange(3), context), [True, False, True]
        )
        long_keys = kernel.prepare_keys(long, np.array([0]), context)
        long_gate = kernel.prepare(long_keys, long, np.array([0]), context)
        assert isinstance(long_gate, GatePrepared)
        # tau=100000, Gamma=2.5e-5, V=1.6e-4: ceil(sqrt(64000)).
        assert long_gate.unitaries.shape[1] == 253
        shifted = replace(table, tone_envelope_offset_ns=np.full((3, 1), 8.0))
        assert np.all(
            kernel.prepare_keys(shifted, np.arange(3), context)
            != kernel.prepare_keys(table, np.arange(3), context)
        )


@pytest.mark.parametrize("bath_scale,segments", [(1.0, 4), (1500.0, 5)])
def test_strang_split_adapts_without_changing_the_four_step_control(
    bath_scale, segments
):
    src = source()
    model = src.model((0,))
    model = replace(
        model,
        identity=f"adaptive-bath-{bath_scale}",
        rates_per_ns=model.rates_per_ns * bath_scale,
        dephasing_per_ns=model.dephasing_per_ns * bath_scale,
    )
    src = ModelSource(src.initial_density, lambda level: replace(model, level=level))
    table = SegmentTable(
        timeline=np.arange(2),
        start_ns=np.array([0.0, 37.0]),
        duration_ns=np.full(2, 128.0),
        level=np.zeros((2, 1), dtype=np.int64),
        tones=np.ones(2, dtype=np.int64),
        tone_port=np.zeros((2, 1), dtype=np.int64),
        tone_frequency_ghz=np.full((2, 1), 0.6),
        tone_amplitude=np.full((2, 1), 0.8),
        tone_theta_rad=np.array([[0.0], [0.713]]),
        tone_envelope=np.zeros((2, 1), dtype=np.int64),
        tone_envelope_offset_ns=np.zeros((2, 1)),
        envelopes=(envelope(),),
    )
    rows = np.arange(2)
    kernel = next(k for k in REGISTRY if k.name == "single_tone_gate")
    with closing(WorkPlan()) as plan:
        context = KernelContext(src, 1e-3, plan)
        assert kernel.guard(table, rows, context).all(), (
            "a split-only rejection must refine the secular time steps"
        )
        keys = kernel.prepare_keys(table, rows, context)
        prepared = kernel.prepare(keys[:1], table, rows[:1], context)
        assert isinstance(prepared, GatePrepared)
        assert prepared.unitaries.shape[1] == segments
        actual = np.repeat(src.initial_density[None], 2, axis=0)
        kernel.apply(
            prepared,
            np.zeros(2, dtype=np.int64),
            table,
            rows,
            actual,
            ApplyContext(1e-3),
        )
        direct = next(k for k in REGISTRY if k.name == "dop853")
        from zcu_tools.simulate.evolution.kernels.dop853 import DOP853Plan

        reference = np.repeat(src.initial_density[None], 2, axis=0)
        direct.apply(
            direct.prepare(
                direct.prepare_keys(table, rows, context), table, rows, context
            ),
            rows,
            table,
            rows,
            reference,
            ApplyContext(
                1e-6, DOP853Plan(np.full(2, "lab"), np.full(2, -1, dtype=np.int64))
            ),
        )
        assert (
            np.max(np.abs(np.diagonal(actual - reference, axis1=-2, axis2=-1))) < 1e-2
        )


def test_grouped_gate_uses_four_steps_when_transfer_nearly_commutes():
    count, duration = 2, 128.0
    pulse = batch(count)
    rates = np.zeros((4, 4))
    rates[0, 1] = rates[2, 3] = 0.01
    x = np.zeros((4, 4), dtype=np.complex128)
    # The two jump lines have exactly the same Bohr frequency. The weak
    # near-resonant drive is the only appreciable source of splitting error.
    x[0, 2] = x[2, 0] = 1e-5
    model = SecularModel(
        (0,),
        "weak-drive-equal-bath-lines",
        np.array([0.0, 0.08, 0.6, 0.68]),
        np.eye(4, dtype=np.complex128),
        (SecularDrive("drive", x, np.zeros_like(x)),),
        rates,
        np.zeros_like(rates),
        coherence_groups=(((0, 1, 0.1 + 0j), (2, 3, 0.1 + 0j)),),
    )
    track = pulse.tracks[0]
    table = SegmentTable(
        timeline=np.arange(count),
        start_ns=track.start_ns,
        duration_ns=np.full(count, duration),
        level=np.zeros((count, 1), dtype=np.int64),
        tones=np.ones(count, dtype=np.int64),
        tone_port=np.zeros((count, 1), dtype=np.int64),
        tone_frequency_ghz=track.frequency_ghz[:, None],
        tone_theta_rad=track.phase_rad[:, None],
        tone_amplitude=np.ones((count, 1)),
        tone_envelope=np.zeros((count, 1), dtype=np.int64),
        tone_envelope_offset_ns=np.zeros((count, 1)),
        envelopes=(envelope(),),
    )
    kernel = next(k for k in REGISTRY if k.name == "single_tone_gate")
    with (
        closing(
            ModelSource(np.eye(4, dtype=np.complex128) / 4, lambda _: model)
        ) as src,
        closing(WorkPlan()) as plan,
    ):
        context = KernelContext(src, 1e-3, plan)
        rows = np.arange(count)
        assert kernel.guard(table, rows, context).all()
        keys = kernel.prepare_keys(table, rows, context)
        assert len(np.unique(keys)) == 1
        gate = kernel.prepare(keys[:1], table, rows[:1], context)
        assert isinstance(gate, GatePrepared)
        np.testing.assert_array_equal(gate.segments, [4])


def circular_gate_case(frequency: float, size: int = 2) -> KernelCase:
    """Smooth circular drive: full lab dynamics have no counter-rotating term."""
    strength = 0.04 if size == 2 else 0.001
    positive = np.diag(np.full(size - 1, strength), 1).astype(np.complex128)
    model = SecularModel(
        (0,),
        f"circular-shaped-{size}-{frequency}",
        np.arange(size, dtype=np.float64) * 0.3,
        np.eye(size, dtype=np.complex128),
        (
            SecularDrive(
                "drive",
                positive + positive.T,
                np.sign(frequency) * 1j * (positive - positive.T),
            ),
        ),
        np.zeros((size, size)),
        np.zeros((size, size)),
    )
    vector = np.zeros(size, dtype=np.complex128)
    vector[:2] = [1 / np.sqrt(2), 1j / np.sqrt(2)]
    initial = np.outer(vector, vector.conj())
    src = ModelSource(initial, lambda level: replace(model, level=level))
    table = SegmentTable(
        timeline=np.arange(2),
        start_ns=np.array([0.0, 37.0]),
        duration_ns=np.full(2, 126.0),
        level=np.zeros((2, 1), dtype=np.int64),
        tones=np.ones(2, dtype=np.int64),
        tone_port=np.zeros((2, 1), dtype=np.int64),
        tone_frequency_ghz=np.full((2, 1), frequency),
        tone_amplitude=np.ones((2, 1)),
        tone_theta_rad=np.array([[0.0], [0.713]]),
        tone_envelope=np.zeros((2, 1), dtype=np.int64),
        tone_envelope_offset_ns=np.full((2, 1), 4.0),
        envelopes=(envelope(),),
    )
    kernel = next(k for k in REGISTRY if k.name == "single_tone_gate")
    return KernelCase(kernel, src, table, np.repeat(initial[None], 2, axis=0))


@pytest.mark.parametrize("frequency", [0.3, 0.37, -0.37])
def test_omission_admission_builds_strong_shaped_gates_with_restored_dynamics(
    frequency,
):
    # At resonance the old ratio and retained-phase proxies both reject this
    # exactly circular Hamiltonian. At 70 MHz detuning its only edge must be
    # restored, including removal of that edge's old virtual diagonal shift.
    case = circular_gate_case(frequency)
    rows = np.arange(2)
    with closing(WorkPlan()) as plan:
        context = KernelContext(case.source, case.budget, plan)
        assert case.kernel.guard(case.table, rows, context).all(), (
            "omission-safe shaped gates must survive strength and phase proxies"
        )
        keys = case.kernel.prepare_keys(case.table, rows, context)
        assert keys[0] == keys[1], "covariant phases must reuse the resolved graph"
        prepared = case.kernel.prepare(keys[:1], case.table, rows[:1], context)
        actual = case.states.copy()
        case.kernel.apply(
            prepared,
            np.zeros(2, dtype=np.int64),
            case.table,
            rows,
            actual,
            ApplyContext(case.budget),
        )
    for row in rows:
        expected = reference(case, int(row), case.states[row])
        # 100x stricter than the contract: distinguish missing-mask error (0.953)
        # from normal integration error without tightening the production solver.
        np.testing.assert_allclose(
            actual[row], expected, atol=case.budget / 100, rtol=0
        )


def test_shaped_gate_declines_connected_retained_graph_over_block_limit():
    # Only guard runs: no 17-state propagator is constructed. This weak chain
    # passed the old strength/phase proxies but needs 17**2 real equations.
    case = circular_gate_case(0.3, size=17)
    with closing(WorkPlan()) as plan:
        context = KernelContext(case.source, case.budget, plan)
        assert not case.kernel.guard(case.table, np.array([0]), context).any(), (
            "shaped gates must enforce the shared retained-block size limit"
        )


def test_mixed_inventory_does_not_charge_rejected_gate_builds_to_usable_keys():
    original = batch(161)
    track = original.tracks[0]
    gains = track.amplitude.copy()
    gains[-1] = 40.0  # Same carrier/shape domain, but outside numerical RWA admission.
    mixed = replace(original, tracks=(replace(track, amplitude=gains),))
    with closing(Engine(1)) as engine:
        result = routing.evolve(engine, source(), (mixed,), cancel=Event())
        assert result.paths.segments_by_kernel.get("single_tone_gate") == 160
        assert sum(result.paths.segments_by_kernel.values()) == 321
        # Complete-inventory cold costs still reject genuinely unamortized runs.
        small = routing.evolve(engine, source(), (batch(2),), cancel=Event())
        assert small.paths.segments_by_kernel.get("shaped_sambe") == 2


@pytest.mark.parametrize("workers", [1, 2])
def test_engine_covariant_density_is_bitwise_stable_under_point_permutation(workers):
    original = batch(1024)
    order = np.arange(1023, -1, -1)
    t = original.tracks[0]
    permuted = replace(
        original,
        points=original.points[order],
        tracks=(
            replace(
                t,
                **{
                    name: getattr(t, name)[order]
                    for name in (
                        "start_ns",
                        "duration_ns",
                        "frequency_ghz",
                        "phase_rad",
                        "amplitude",
                        "envelope_index",
                        "active",
                    )
                },
            ),
        ),
        end_ns=original.end_ns[order],
    )
    with closing(Engine(1, chunks_per_worker=1)) as reference:
        expected = routing.evolve(reference, source(), (original,), cancel=Event())
    with closing(Engine(workers, chunks_per_worker=7)) as engine:
        actual = routing.evolve(engine, source(), (permuted,), cancel=Event())
    assert actual.paths.segments_by_kernel == expected.paths.segments_by_kernel
    assert actual.paths.segments_by_kernel["single_tone_gate"] == 1024
    np.testing.assert_array_equal(
        actual.densities[np.argsort(actual.points)],
        expected.densities[np.argsort(expected.points)],
    )
