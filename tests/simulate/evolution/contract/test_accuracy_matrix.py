"""Engine family accuracy against a converged independent full-Lindblad oracle."""

import sys
from collections.abc import Callable
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest
from zcu_tools.simulate import routing as segment_routing
from zcu_tools.simulate.evolution import (
    CaptureBuffer,
    Engine,
    EnvelopeSpec,
    ModelSource,
    NoValidKernel,
    RWAGuardMetric,
    TimelineBatch,
    common_frame_diagnostic,
    load_reference,
    multitone_rwa_diagnostic,
    read_capture_metadata,
    segment_spans,
    write_reference,
)
from zcu_tools.simulate.routing import RoutingHistory

from .accuracy import AccuracyMeasurement, measurement_property, require_families
from .accuracy_cases import (
    COMPLEX_SINGLE_GATE_CASES,
    CPU_DP54_CASES,
    DISSIPATIVE_DC_CASES,
    OPENCL_CASES,
    AccuracyCase,
    accuracy_case,
    cpu_dp54_case,
    drive_track,
    history_case,
    multisegment_case,
    multitone_phase_case,
    single_gate_diagonal_case,
    timeline,
)
from .guard_edge_cases import (
    EDGE_FAMILIES,
    constant_multitone_guard_case,
    grouped_guard_edge_case,
    guard_edge_case,
)
from .interaction_reference import interaction_reference
from .reference import ReferenceResult, converged_reference, density_error

CASE_NAMES = (
    "idle_coherence",
    "weak_plateau",
    "strong_plateau",
    "shaped_complex",
    "two_carriers",
    "continuous_flux",
    "joint_gate_inventory",
    "joint_constant",
    "low_carrier",
    "linear_shaped",
    "linear_plateau",
    "nearby_carriers",
    "cheap_sampled_nearby",
    "cheap_sampled_separated",
    "sampled_multitone_phase_sequence",
    "sampled_multitone_short_sweep_32",
    "adiabatic_ramp",
    "single_tone_sideband",
    *COMPLEX_SINGLE_GATE_CASES,
    "single_gate_diagonal_inside_real",
    *DISSIPATIVE_DC_CASES,
)
KNOWN_EDGE_ERRORS = {
    "shaped_sambe": 0.0030915535285839482,
}
PINNED = tuple(
    pytest.param(name, family, id=f"{name}-{family}")
    for name in CASE_NAMES
    for family in accuracy_case(name).families
)


@pytest.fixture(scope="session")
def matrix_reference(
    pytestconfig: pytest.Config,
) -> Callable[[AccuracyCase], ReferenceResult]:
    """Solve each named matrix input once per session in this pytest worker.

    Sources/history remain fresh per test; cached arrays contain only oracle
    results for these deterministic physical inputs, never routing products.
    Long DC and cheap sampled references also persist in pytest's local cache,
    keyed by complete physics, oracle source, tolerances and dependency versions.
    """
    oracle_code = b"".join(
        Path(__file__).with_name(name).read_bytes()
        for name in ("interaction_reference.py", "reference.py")
    )
    dependencies = sys.version + "".join(
        version(name) for name in ("numpy", "scipy", "numba")
    )
    oracle_hash = sha256(oracle_code + dependencies.encode()).hexdigest()
    interaction_cache = pytestconfig.cache.mkdir("interaction-reference") / oracle_hash
    sampled_cache = pytestconfig.cache.mkdir("sampled-reference") / oracle_hash
    results: dict[tuple[str, int], ReferenceResult] = {}

    def reference_for(case: AccuracyCase) -> ReferenceResult:
        key = case.name, len(case.batch.points)
        if key not in results:
            if case.name in DISSIPATIVE_DC_CASES:
                results[key] = _persistent_reference(
                    case, interaction_cache, interaction_reference
                )
            elif case.name in ("cheap_sampled_nearby", "cheap_sampled_separated"):
                results[key] = _persistent_reference(
                    case, sampled_cache, converged_reference
                )
            elif case.name == "sampled_multitone_short_sweep_32":
                results[key] = interaction_reference(case.source, case.batch)
                assert results[key].convergence_error <= 2e-6
            else:
                results[key] = converged_reference(case.source, case.batch)
        return results[key]

    return reference_for


def _persistent_reference(
    case: AccuracyCase,
    cache: Path,
    solve: Callable[[ModelSource, TimelineBatch], ReferenceResult],
) -> ReferenceResult:
    try:
        result = load_reference(cache, case.source, case.batch)
    except FileNotFoundError:
        result = solve(case.source, case.batch)
        assert result.convergence_error <= 2e-6
        write_reference(cache, case.source, case.batch, result)
    assert result.convergence_error <= 2e-6
    return result


@pytest.mark.parametrize("name,family", PINNED)
def test_pinned_family_density(
    name: str,
    family: str,
    request: pytest.FixtureRequest,
    matrix_reference: Callable[[AccuracyCase], ReferenceResult],
) -> None:
    case = accuracy_case(name)
    reference = matrix_reference(case)
    families = (case.idle_family, family) if case.idle_family is not None else (family,)
    diagonal_edge = name in (
        "single_gate_diagonal_inside",
        "single_gate_diagonal_inside_real",
    )
    budget = 2e-3 if name in COMPLEX_SINGLE_GATE_CASES and not diagonal_edge else 1e-3
    with closing(Engine(1, backend="cpu")) as engine:
        result = segment_routing.evolve(
            engine, case.source, (case.batch,), budget=budget, families=families
        )
    require_families(result.paths, families)
    if case.idle_family is not None:
        actual = {
            name for name, count in result.paths.segments_by_kernel.items() if count > 0
        }
        assert actual == set(families), (
            f"unexpected pinned path: {dict(result.paths.segments_by_kernel)}"
        )
    error = density_error(result.densities, reference.density)
    request.node.user_properties.append(
        measurement_property(
            AccuracyMeasurement(
                name + "/pinned", family, error, reference.convergence_error
            )
        )
    )
    limit = budget if diagonal_edge else 2e-3
    assert error <= limit, f"{name}/{family}: density error {error:.9g} > {limit}"


@pytest.mark.parametrize("complex_envelope", [True, False], ids=["complex", "real"])
def test_single_gate_diagonal_density(
    complex_envelope: bool,
    request: pytest.FixtureRequest,
    matrix_reference: Callable[[AccuracyCase], ReferenceResult],
) -> None:
    budget = 1e-3
    family = "single_tone_gate"
    case = single_gate_diagonal_case(inside=False, complex_envelope=complex_envelope)
    with (
        closing(case.source),
        closing(Engine(1, backend="cpu")) as gate,
        closing(Engine(1, backend="cpu")) as default,
    ):
        with pytest.raises(NoValidKernel) as refusal:
            segment_routing.inspect_dispatch(
                gate, case.source, (case.batch,), budget=budget, families=(family,)
            )
        assert refusal.value.attempted == (family,)
        actual = segment_routing.evolve(
            default, case.source, (case.batch,), budget=budget
        )
        reference = matrix_reference(case)
    (fallback,) = actual.paths.segments_by_kernel
    assert fallback != family
    error = density_error(actual.densities, reference.density)
    request.node.user_properties.append(
        measurement_property(
            AccuracyMeasurement(case.name, fallback, error, reference.convergence_error)
        )
    )
    assert error <= budget, f"{case.name}: density error {error:.9g} > {budget}"


@pytest.mark.parametrize(
    "shape,gain",
    [("gaussian", 0.6), ("sampled", 0.6), ("flat_top", 0.5), ("drag", 0.5)],
)
@pytest.mark.parametrize("repeats,varying_phases", [(1, True), (7, False), (7, True)])
def test_multitone_gate_dual_phase_density(
    shape: str,
    gain: float,
    repeats: int,
    varying_phases: bool,
    request: pytest.FixtureRequest,
    matrix_reference: Callable[[AccuracyCase], ReferenceResult],
) -> None:
    """A checked full-drive key plays once or repeatedly at independent phases."""
    case = multitone_phase_case(
        shape, repeats, varying_phases=varying_phases, gain=gain
    )
    reference = matrix_reference(case)
    with closing(Engine(1)) as engine:
        result = segment_routing.evolve(
            engine, case.source, (case.batch,), families=("multitone_gate",)
        )
    require_families(result.paths, ("multitone_gate",))
    error = density_error(result.densities, reference.density)
    request.node.user_properties.append(
        measurement_property(
            AccuracyMeasurement(
                case.name, "multitone_gate", error, reference.convergence_error
            )
        )
    )
    assert error <= 2e-3


@pytest.mark.parametrize("name", CPU_DP54_CASES)
def test_cpu_dp54_density(name: str, request: pytest.FixtureRequest) -> None:
    case = cpu_dp54_case(name)
    families = (case.idle_family, *case.families) if case.idle_family else case.families
    with (
        closing(case.source),
        closing(Engine(1, backend="cpu")) as engine,
    ):
        result = segment_routing.evolve(
            engine, case.source, (case.batch,), telemetry=True, families=families
        )
        require_families(result.paths, families)
        report = result.paths.routing["dop853"]
        assert report.dp54_rows == len(case.batch.points)
        assert report.dop853_rows == 0
        reference = interaction_reference(
            case.source, case.batch, max_step_ns=case.interaction_max_step_ns
        )
    error = density_error(result.densities, reference.density)
    request.node.user_properties.append(
        measurement_property(
            AccuracyMeasurement(name, "dop853", error, reference.convergence_error)
        )
    )
    assert reference.convergence_error <= 2e-6
    assert error <= 2e-3, f"{name}: density error {error:.9g} > 2e-3"


@pytest.mark.requires_opencl
@pytest.mark.parametrize(
    ("name", "budget", "dp54"),
    [
        *(pytest.param(name, 1e-3, True, id=name) for name in OPENCL_CASES),
        pytest.param("cpu_dp54_two_tone_960", 1e-3, True, id="synthetic-two-tone-960"),
        pytest.param("cpu_dp54_duration_edge", 1e-3, True, id="duration_edge"),
        pytest.param("sampled_gaussian_9", 0.999e-3, False, id="tight-budget"),
        pytest.param(
            "sampled_grouped_bath", 0.999e-3, False, id="grouped-tight-budget"
        ),
    ],
)
def test_opencl_dop853_density(
    name: str,
    budget: float,
    dp54: bool,
    request: pytest.FixtureRequest,
) -> None:
    case = cpu_dp54_case(name) if name in CPU_DP54_CASES else accuracy_case(name)
    families = (case.idle_family, *case.families) if case.idle_family else case.families
    with closing(case.source):
        with closing(Engine(1, backend="opencl", chunks_per_worker=1)) as engine:
            result = segment_routing.evolve(
                engine,
                case.source,
                (case.batch,),
                budget=budget,
                telemetry=True,
                families=families,
            )
        require_families(result.paths, families)
        report = result.paths.routing["dop853"]
        assert report.opencl_rows == len(case.batch.points)
        assert report.dp54_rows == (report.opencl_rows if dp54 else 0)
        assert report.dop853_rows == (0 if dp54 else report.opencl_rows)
        assert result.paths.max_trace_error <= 1e-8
        densities = result.densities
        assert np.max(np.abs(densities - densities.conj().swapaxes(-1, -2))) <= 1e-10

        reference = interaction_reference(
            case.source, case.batch, max_step_ns=case.interaction_max_step_ns
        )
        assert reference.convergence_error <= 2e-6
        with closing(Engine(1, backend="cpu")) as engine:
            cpu = segment_routing.evolve(
                engine, case.source, (case.batch,), budget=budget, families=families
            )
    error = density_error(densities, reference.density)
    method = "dp54" if dp54 else "dop853"
    request.node.user_properties.append(
        measurement_property(
            AccuracyMeasurement(
                f"{name}/{method}", "dop853/opencl", error, reference.convergence_error
            )
        )
    )
    cpu_error = density_error(densities, cpu.densities)
    request.node.user_properties.extend(
        [
            ("cpu_parity_error", cpu_error),
            ("execution_device", result.paths.execution_device),
        ]
    )
    assert error <= 2e-3 and cpu_error < 1e-3, (
        f"{name}/{method}: GPU–oracle density error {error:.9g}; "
        f"GPU–CPU density error {cpu_error:.9g}"
    )


def test_multitone_gate_mixed_phase_keys_density(
    matrix_reference: Callable[[AccuracyCase], ReferenceResult],
) -> None:
    """One evolve plays distinct waveform keys, including a constant+sampled pair."""
    cases = (
        multitone_phase_case("gaussian", 7),
        multitone_phase_case("sampled", 7),
        multitone_phase_case("constant_sampled", 7, gain=0.5),
    )
    batches = tuple(
        replace(case.batch, points=np.array([point]))
        for point, case in enumerate(cases)
    )
    with closing(Engine(1)) as engine:
        result = segment_routing.evolve(
            engine,
            cases[0].source,
            batches,
            telemetry=True,
            families=("multitone_gate",),
        )
    require_families(result.paths, ("multitone_gate",))
    assert result.paths.routing["multitone_gate"].prepare_key_builds == len(batches)
    for point, case in enumerate(cases):
        reference = matrix_reference(case)
        assert (
            density_error(result.densities[point : point + 1], reference.density)
            <= 2e-3
        )


@pytest.mark.parametrize("family", EDGE_FAMILIES)
def test_guard_edge_density(
    family: str,
    request: pytest.FixtureRequest,
    matrix_reference: Callable[[AccuracyCase], ReferenceResult],
) -> None:
    case = guard_edge_case(family)
    if family == "common_frame":
        pump, probe = case.batch.tracks
        diagnostic = common_frame_diagnostic(
            case.source.model((0,)),
            (pump.port, probe.port),
            (float(pump.frequency_ghz[0]), float(probe.frequency_ghz[0])),
            (float(pump.amplitude[0]), float(probe.amplitude[0])),
            float(case.batch.end_ns[0]),
        )
        assert diagnostic.accepted
        coherent = diagnostic.coherent
        assert isinstance(coherent, RWAGuardMetric)
        assert coherent.passed
        assert 0.99 * coherent.threshold <= coherent.value <= coherent.threshold
        request.node.user_properties.append(
            ("common_frame_coherent", str(coherent.value))
        )
    reference = matrix_reference(case)
    with closing(Engine(1)) as engine:
        result = segment_routing.evolve(
            engine, case.source, (case.batch,), families=(family,)
        )
    require_families(result.paths, (family,))
    error = density_error(result.densities, reference.density)
    request.node.user_properties.append(
        measurement_property(
            AccuracyMeasurement(case.name, family, error, reference.convergence_error)
        )
    )
    if family in KNOWN_EDGE_ERRORS:
        # Route and oracle failures must fail independently, not become xfails.
        request.node.add_marker(
            pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason=(
                    f"{family} guard-edge density error "
                    f"{KNOWN_EDGE_ERRORS[family]:.9g} > 2e-3"
                ),
            )
        )
    assert error <= 2e-3, f"{case.name}: density error {error:.9g} > 2e-3"


@pytest.mark.parametrize("family", ["single_tone_gate", "common_frame"])
def test_grouped_guard_edge_density(
    family: str,
    request: pytest.FixtureRequest,
    matrix_reference: Callable[[AccuracyCase], ReferenceResult],
) -> None:
    inside = grouped_guard_edge_case(family)
    outside = grouped_guard_edge_case(family, outside=True)
    with closing(inside.source), closing(outside.source), closing(Engine(1)) as engine:
        if family == "common_frame":
            for case, reason in ((inside, "accepted"), (outside, "bath")):
                pump, probe = case.batch.tracks
                metric = common_frame_diagnostic(
                    case.source.model((0,)),
                    (pump.port, probe.port),
                    (float(pump.frequency_ghz[0]), float(probe.frequency_ghz[0])),
                    (float(pump.amplitude[0]), float(probe.amplitude[0])),
                    float(case.batch.end_ns[0]),
                )
                assert metric.reason == reason, metric
                assert isinstance(metric.bath, RWAGuardMetric)
                assert metric.bath.value == pytest.approx(
                    metric.bath.threshold, rel=1e-3
                )
        else:
            with pytest.raises(NoValidKernel, match="split budget"):
                segment_routing.inspect_dispatch(
                    engine, outside.source, (outside.batch,), families=(family,)
                )
        result = segment_routing.evolve(
            engine, inside.source, (inside.batch,), families=(family,)
        )
        assert not result.paths.guard_failed_by_family
        require_families(result.paths, (family,))
        reference = matrix_reference(inside)
    error = density_error(result.densities, reference.density)
    request.node.user_properties.append(
        measurement_property(
            AccuracyMeasurement(inside.name, family, error, reference.convergence_error)
        )
    )
    assert error <= 2e-3, f"{inside.name}: density error {error:.9g} > 2e-3"


def test_constant_multitone_guard_edge_density(request: pytest.FixtureRequest) -> None:
    """Bracket constant admission, then compare both admitted complex densities."""
    inside_source, inside_batch = constant_multitone_guard_case(184.5 * (1 - 1e-6))
    with closing(inside_source):
        outside_source, outside_batch = constant_multitone_guard_case(184.5 * 1.01)
        with closing(outside_source):
            budget = 1e-3
            for source, batch, accepted, expected_secular in (
                (inside_source, inside_batch, True, 1.475998524e-4),
                (outside_source, outside_batch, False, 1.49076e-4),
            ):
                pump, probe = batch.tracks
                diagnostic = multitone_rwa_diagnostic(
                    source.model((0,)),
                    (pump.port, probe.port),
                    (float(pump.frequency_ghz[0]), float(probe.frequency_ghz[0])),
                    (float(pump.amplitude[0]), float(probe.amplitude[0])),
                    float(batch.end_ns[0]),
                    budget=budget,
                )
                assert diagnostic.accepted is accepted
                for metric in (
                    diagnostic.budget,
                    diagnostic.carrier_ghz,
                    diagnostic.omission_transfer,
                    diagnostic.omission_phase_rad,
                    diagnostic.real_dimension,
                ):
                    assert isinstance(metric, RWAGuardMetric)
                    assert metric.passed
                secular = diagnostic.secular_accumulation
                assert isinstance(secular, RWAGuardMetric)
                assert secular.passed is accepted
                # Hand calculation: epsilon=.002, Omega_ret=.2 GHz.
                assert secular.value == pytest.approx(expected_secular, rel=1e-12)
                assert secular.threshold == 1.476e-4
                if accepted:
                    assert secular.value / secular.threshold == pytest.approx(
                        1 - 1e-6, rel=1e-12
                    )
                request.node.user_properties.append(
                    (
                        "constant_multitone_secular_"
                        + ("inside" if accepted else "outside"),
                        str(secular.value),
                    )
                )
            with (
                closing(Engine(1)) as engine,
                pytest.raises(NoValidKernel),
            ):
                segment_routing.inspect_dispatch(
                    engine,
                    outside_source,
                    (outside_batch,),
                    budget=budget,
                    families=("multitone_rwa",),
                )
            with closing(Engine(1)) as engine:
                result = segment_routing.evolve(
                    engine,
                    inside_source,
                    (inside_batch,),
                    budget=budget,
                    families=("multitone_rwa",),
                )
            require_families(result.paths, ("multitone_rwa",))
            # Query and pinned routing must pass before paying for four independent
            # integrations: two points at each of the two reference tolerances.
            reference = converged_reference(inside_source, inside_batch)
            error = density_error(result.densities, reference.density)
            request.node.user_properties.append(
                measurement_property(
                    AccuracyMeasurement(
                        "guard_edge/constant_multitone_rwa",
                        "multitone_rwa",
                        error,
                        reference.convergence_error,
                    )
                )
            )
            assert error <= 2e-3, (
                f"constant multitone guard-edge density error {error:.9g} > 2e-3"
            )


def test_sampled_multitone_spot_edge_density(request: pytest.FixtureRequest) -> None:
    """A sampled pair just inside the measured spot limit passes full density."""
    case = accuracy_case("joint_gate_inventory")
    batch = timeline(1, 1.5)
    envelope = EnvelopeSpec(
        "sampled", np.array([0.8, 1.0, 0.9], complex), np.array([0.0, 0.75, 1.5])
    )
    tracks = tuple(
        drive_track(
            batch,
            envelope,
            frequency=float(track.frequency_ghz[0]),
            gain=0.43,
            port=track.port,
        )
        for track in case.batch.tracks
    )
    batch = replace(batch, tracks=tracks)
    budget = 1e-3
    capture = CaptureBuffer()
    with (
        closing(case.source),
        closing(Engine(1, backend="cpu")) as engine,
    ):
        result = segment_routing.evolve(
            engine,
            case.source,
            (batch,),
            budget=budget,
            capture=capture,
            families=("multitone_rwa",),
        )
        require_families(result.paths, ("multitone_rwa",))
        (admission,) = read_capture_metadata(capture.records[0])[
            "sampled_rwa_admissions"
        ]
        assert admission["decision"] == "accepted"
        (spot,) = admission["spots"]
        probe_error = spot["max_density_error"]
        assert probe_error is not None
        assert 0.095 * budget < probe_error <= 0.1 * budget
        reference = converged_reference(case.source, batch)
    error = density_error(result.densities, reference.density)
    request.node.user_properties.append(
        measurement_property(
            AccuracyMeasurement(
                "guard_edge/sampled_multitone_rwa",
                "multitone_rwa",
                error,
                reference.convergence_error,
            )
        )
    )
    request.node.user_properties.append(("sampled_multitone_spot_error", probe_error))
    assert error <= 2e-3, (
        f"sampled multitone spot-edge density error {error:.9g} > 2e-3"
    )


@pytest.mark.parametrize("name", CASE_NAMES)
def test_default_empty_and_warm_history_density(
    name: str,
    request: pytest.FixtureRequest,
    matrix_reference: Callable[[AccuracyCase], ReferenceResult],
) -> None:
    case = accuracy_case(name)
    with closing(Engine(1, backend="cpu")) as engine:
        for state in ("empty", "warm"):
            result = segment_routing.evolve(engine, case.source, (case.batch,))
            assert result.paths.segments_by_kernel
            reference = matrix_reference(case)
            error = density_error(result.densities, reference.density)
            for family, count in result.paths.segments_by_kernel.items():
                if count:
                    request.node.user_properties.append(
                        measurement_property(
                            AccuracyMeasurement(
                                name + "/" + state,
                                family,
                                error,
                                reference.convergence_error,
                            )
                        )
                    )
            assert error <= 2e-3, f"{name}/{state}: density error {error:.9g} > 2e-3"


# Against CPU DP5(4), funding the same DOP853 probes takes three copies
# of each isolated 384 ns phase and two copies of the two-amplitude sequence.
@pytest.mark.parametrize(
    "name, expected_spots, copies",
    [("cheap_sampled_separated", 2, 3), ("sampled_multitone_phase_sequence", 6, 2)],
)
def test_sampled_multitone_rejects_each_failed_group(
    name: str,
    expected_spots: int,
    copies: int,
    request: pytest.FixtureRequest,
    matrix_reference: Callable[[AccuracyCase], ReferenceResult],
) -> None:
    case = accuracy_case(name)
    # Keep the piecewise-linear drive but add knot restarts to direct playback.
    # These cases must pay for and fail the probe, not fall back on price alone.
    tracks = []
    for track in case.batch.tracks:
        (envelope,) = track.envelopes
        time = envelope.sample_ns
        knots = np.interp(
            np.linspace(0, len(time) - 1, (len(time) - 1) * 64 + 1),
            np.arange(len(time)),
            time,
        )
        dense = replace(envelope, sample_ns=knots, samples=envelope.values(knots))
        tracks.append(replace(track, envelopes=(dense,)))
    batch = replace(case.batch, tracks=tuple(tracks))
    # One consumer cannot repay its own DOP853 probe. Duplicate each isolated
    # phase where needed without changing its drive or independent reference.
    stride = int(batch.points.max()) + 1
    batches = tuple(
        replace(batch, points=batch.points + index * stride) for index in range(copies)
    )
    expected_rows = copies * sum(len(spans) for spans in segment_spans(batch))
    with closing(Engine(1, backend="cpu")) as engine:
        inspection = segment_routing.inspect_dispatch(
            engine, case.source, batches, families=("multitone_rwa", "dop853")
        )
        result = segment_routing.evolve(
            engine,
            case.source,
            batches,
            telemetry=True,
            families=("multitone_rwa", "dop853"),
        )
    assert len(inspection.rows) == expected_rows
    for row in inspection.rows:
        assert row.family == "dop853"
        assert any(
            candidate.family == "multitone_rwa" and candidate.guard == "rejected"
            for candidate in row.candidates
        )
    assert result.paths.segments_by_kernel == {"dop853": expected_rows}
    routing = result.paths.routing["multitone_rwa"]
    assert routing.admission_rows == expected_spots
    assert routing.rejected_rows == expected_rows
    reference = matrix_reference(case)
    error = density_error(result.densities, np.tile(reference.density, (copies, 1, 1)))
    request.node.user_properties.append(
        measurement_property(
            AccuracyMeasurement(
                name + "/spot_fallback", "dop853", error, reference.convergence_error
            )
        )
    )
    assert error <= 2e-3


def test_multisegment_final_density(
    request: pytest.FixtureRequest,
    matrix_reference: Callable[[AccuracyCase], ReferenceResult],
) -> None:
    case = replace(multisegment_case(), name="multisegment")
    batch = case.batch
    assert all(len(spans) >= 4 for spans in segment_spans(batch))
    reference = matrix_reference(case)
    with closing(Engine(1)) as engine:
        result = segment_routing.evolve(
            engine, case.source, (batch,), families=("t4", "t6")
        )
    require_families(result.paths, ("t4", "t6"))
    error = density_error(result.densities, reference.density)
    for family in result.paths.segments_by_kernel:
        request.node.user_properties.append(
            measurement_property(
                AccuracyMeasurement(
                    "multisegment/final", family, error, reference.convergence_error
                )
            )
        )
    assert error <= 2e-3


def test_only_current_inventory_changes_route_with_both_densities_validated(
    request: pytest.FixtureRequest,
    matrix_reference: Callable[[AccuracyCase], ReferenceResult],
) -> None:
    history = RoutingHistory()
    small = history_case(2, history)
    inventory = history_case(8, history)
    with closing(Engine(1)) as engine:
        results = [
            segment_routing.evolve(engine, small.source, (small.batch,)),
            segment_routing.evolve(engine, inventory.source, (inventory.batch,)),
            segment_routing.evolve(engine, small.source, (small.batch,)),
        ]
    require_families(results[0].paths, ("shaped_sambe",))
    require_families(results[1].paths, ("single_tone_gate",))
    require_families(results[2].paths, ("shaped_sambe",))
    for state, case, result in zip(
        ("empty", "inventory", "warm"), (small, inventory, small), results, strict=True
    ):
        reference = matrix_reference(case)
        error = density_error(result.densities, reference.density)
        for family in result.paths.segments_by_kernel:
            request.node.user_properties.append(
                measurement_property(
                    AccuracyMeasurement(
                        "history/" + state, family, error, reference.convergence_error
                    )
                )
            )
        assert error <= 2e-3, f"history/{state}: density error {error:.9g} > 2e-3"
