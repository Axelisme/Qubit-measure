"""Public Engine Floquet admission, fallback routing and full-density checks."""

import json
import warnings
from contextlib import closing
from dataclasses import replace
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
    SecularDrive,
    SecularModel,
    read_capture_metadata,
)

from .contract.accuracy_cases import coherent_source, drive_track, timeline
from .contract.floquet_cases import floquet_case, prefix_deferred_case
from .contract.interaction_reference import interaction_reference
from .contract.reference import converged_reference, density_error

_EXPECTED_ROWS = json.loads(
    Path(__file__).with_name("contract").joinpath("floquet_admission.json").read_text()
)["rows"]
_NAMES = (
    "legacy",
    "sideband",
    "bound-refusal",
    "dynamic-range",
    "invalid-frame",
    "mixed-duration",
    "mixed-gain",
)
# ADR-0078: short CPU fallbacks use the fixed physical accuracy budget.
# The long mixed-duration control keeps its pre-staging snapshot.
_CONVERGED_REFERENCE_CASES = {
    "bound-refusal",
    "dynamic-range",
    "invalid-frame",
    "mixed-gain",
}


@pytest.mark.parametrize(("index", "name"), enumerate(_NAMES))
def test_floquet_admission_and_density(index: int, name: str) -> None:
    expected = _EXPECTED_ROWS[index]
    case = floquet_case(name)
    with closing(case.source), closing(Engine(1)) as pinned:
        if expected["accepted"]:
            admitted = segment_routing.evolve(
                pinned, case.source, (case.batch,), families=("floquet",)
            )
            assert admitted.paths.segments_by_kernel == {
                "floquet": len(case.batch.points)
            }
        elif name == "invalid-frame":
            with pytest.raises(NoValidKernel) as failure:
                segment_routing.evolve(
                    pinned, case.source, (case.batch,), families=("floquet",)
                )
            refusal = expected["refusal"]
            assert failure.value.points == tuple(refusal["points"])
            assert failure.value.segments == tuple(refusal["segments"])
            assert failure.value.attempted == tuple(refusal["attempted"])
        else:
            with pytest.warns(RuntimeWarning, match="guard.*floquet"):
                playable = segment_routing.evolve(
                    pinned, case.source, (case.batch,), families=("floquet",)
                )
            assert playable.paths.guard_failed_by_family == {
                "floquet": len(expected["refusal"]["points"])
            }
            assert playable.paths.segments_by_kernel == {
                "floquet": len(case.batch.points)
            }
        with closing(Engine(1)) as engine:
            result = segment_routing.evolve(
                engine,
                case.source,
                (case.batch,),
                telemetry=True,
                families=("floquet", "dop853"),
            )
        assert result.paths.segments_by_kernel == expected["families"]
        routing = result.paths.routing.get("floquet")
        assert (0 if routing is None else routing.rejected_rows) == expected[
            "rejected_rows"
        ]
        if name in _CONVERGED_REFERENCE_CASES:
            reference = converged_reference(case.source, case.batch)
            assert density_error(result.densities, reference.density) <= 2e-3
        else:
            density = np.array(expected["density_real"]) + 1j * np.array(
                expected["density_imag"]
            )
            np.testing.assert_allclose(result.densities, density, rtol=0, atol=2e-12)


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("name", ["sideband", "bound-refusal"])
def test_prefix_and_deferred_rows_share_frames_within_each_evolve(
    workers: int, name: str
) -> None:
    case = prefix_deferred_case(name)
    with (
        closing(case.source),
        closing(Engine(workers)) as engine,
    ):
        first = segment_routing.evolve(
            engine,
            case.source,
            (case.batch,),
            telemetry=True,
            families=("floquet", "t6", "dop853"),
        )
        second = segment_routing.evolve(
            engine,
            case.source,
            (case.batch,),
            telemetry=True,
            families=("floquet", "t6", "dop853"),
        )
    for result in (first, second):
        assert result.paths.routing["floquet"].prepare_builds == 2
        if name == "sideband":
            assert result.paths.routing["floquet"].rejected_rows == 0
            assert result.paths.segments_by_kernel["floquet"] == 4
        else:
            assert result.paths.routing["floquet"].rejected_rows == 3
            assert "floquet" not in result.paths.segments_by_kernel
    assert first.paths.segments_by_kernel == second.paths.segments_by_kernel
    np.testing.assert_array_equal(first.densities, second.densities)


def _stark_plateau(
    count: int,
    start: float,
    source_density: np.ndarray,
    *,
    duration: float = 1000.0,
    fast_bath: bool = True,
    grouped_bath: bool = False,
):
    case = floquet_case("sideband")
    with closing(case.source):
        template = case.source.model((0,))
    stark = np.zeros((3, 3), complex)
    stark[1, 2] = stark[2, 1] = 0.02
    probe = np.zeros_like(stark)
    probe[0, 1] = probe[1, 0] = 0.02
    rates = np.zeros((3, 3))
    if fast_bath:
        rates[0, 1], rates[1, 2] = 0.02, 0.035
    model = replace(
        template,
        energies_ghz=np.array([0.0, 0.13, 0.26]),
        eigenvectors=np.eye(3, dtype=complex),
        drives=(
            replace(
                template.drives[0],
                in_phase_ghz=stark,
                quadrature_ghz=np.zeros_like(stark),
            ),
            replace(
                template.drives[1],
                in_phase_ghz=probe,
                quadrature_ghz=np.zeros_like(probe),
            ),
        ),
        rates_per_ns=rates,
        dephasing_per_ns=np.zeros_like(rates),
        coherence_groups=(
            (
                (
                    (0, 1, complex(np.sqrt(rates[0, 1]))),
                    (1, 2, 1j * np.sqrt(rates[1, 2])),
                ),
            )
            if grouped_bath
            else ()
        ),
    )
    batch = timeline(count, duration)
    envelope = EnvelopeSpec("constant")
    tracks = (
        drive_track(batch, envelope, frequency=0.18, gain=0.2, port="stark"),
        drive_track(batch, envelope, frequency=0.11, gain=2e-5, port="probe"),
    )
    return ModelSource(
        source_density, lambda level: replace(model, level=level)
    ), replace(
        batch,
        end_ns=batch.end_ns + start,
        tracks=tuple(
            replace(track, start_ns=track.start_ns + start) for track in tracks
        ),
    )


def _cold_input():
    # The Stark tone mixes two nearly empty levels. The nonzero probe couples
    # the populated ground level, so the complete solve is not static.
    return np.diag([0.9999, 0.00008, 0.00002]).astype(complex)


def test_known_density_admits_stark_plateau_with_fast_bath() -> None:
    source, batch = _stark_plateau(1, 0.0, _cold_input())
    budget = 1e-3
    with closing(source), closing(Engine(1)) as engine:
        result = segment_routing.evolve(engine, source, (batch,), budget=budget)
        assert result.paths.segments_by_kernel == {"floquet": 1}
        assert result.paths.guard_failed_by_family == {}
        reference = converged_reference(source, batch)
    difference = result.densities - reference.density
    assert np.linalg.svd(difference[0], compute_uv=False).sum() <= budget


def test_continuation_uses_each_timeline_density_not_the_source() -> None:
    hot = np.diag([0.5, 0.4, 0.1]).astype(complex)
    source, batch = _stark_plateau(2, 10.0, hot)
    batch = replace(
        batch,
        start_ns=np.full(2, 10.0),
        initial_densities=np.stack((_cold_input(), hot)),
    )
    with closing(source), closing(Engine(1)) as engine:
        result = segment_routing.evolve(engine, source, (batch,), telemetry=True)
    assert result.paths.segments_by_kernel == {"floquet": 1, "dop853": 1}
    assert result.paths.routing["floquet"].rejected_rows == 1
    assert result.paths.guard_failed_by_family == {}


@pytest.mark.parametrize("idle_ns", [0.0, 10.0], ids=["legacy", "unknown-input"])
def test_state_bound_setup_does_not_change_legacy_price_order(idle_ns: float) -> None:
    # Without a fast bath the input-independent guard passes the same controls.
    source, batch = _stark_plateau(
        1, idle_ns, _cold_input(), duration=16.0, fast_bath=False
    )
    with closing(source), closing(Engine(1)) as engine:
        result = segment_routing.evolve(
            engine, source, (batch,), families=("t4", "floquet", "dop853")
        )
    expected = {"floquet": 1} if idle_ns == 0 else {"t4": 1, "floquet": 1}
    assert result.paths.segments_by_kernel == expected


def test_only_refused_row_pays_state_bound_setup_before_direct_fallback() -> None:
    source, batch = _stark_plateau(1, 0.0, _cold_input(), duration=16.0)
    with closing(source), closing(Engine(1)) as engine:
        result = segment_routing.evolve(
            engine, source, (batch,), telemetry=True, families=("floquet", "dop853")
        )
        pinned = segment_routing.evolve(engine, source, (batch,), families=("floquet",))
    assert result.paths.segments_by_kernel == {"dop853": 1}
    # The original price tried Floquet first. The refusal only changes price
    # for the extra state-bound work, which a pinned call does not compare.
    assert "floquet" in result.paths.routing
    assert result.paths.routing["floquet"].rejected_rows == 1
    assert pinned.paths.segments_by_kernel == {"floquet": 1}
    assert pinned.paths.guard_failed_by_family == {}


@pytest.mark.parametrize(("forced_point", "workers"), [(0, 1), (1, 1), (1, 2)])
def test_automatic_row_shares_frame_kick_with_checked_pin(
    forced_point: int, workers: int
) -> None:
    # At this duration the automatic row can afford the state check, but not
    # a cold kick. Both plateaus follow idle, so their input is not yet known.
    source, batch = _stark_plateau(2, 10.0, _cold_input(), duration=16.0)
    routes = {
        segment_routing.RowKey(0, forced_point, 1): segment_routing.Use("floquet")
    }
    with (
        closing(source),
        closing(Engine(workers, chunks_per_worker=1, backend="cpu")) as engine,
    ):
        result = segment_routing.evolve(
            engine,
            source,
            (batch,),
            routes=routes,
            families=("t4", "floquet", "dop853"),
        )
    assert result.paths.segments_by_kernel == {"t4": 2, "floquet": 2}
    assert result.paths.guard_failed_by_family == {}


def test_shared_kick_charges_only_rows_that_can_pay_their_share() -> None:
    source, batch = _stark_plateau(4, 0.0, _cold_input())
    # The longer rows can pay half the kick, but not all of it. The 22 ns
    # row could pay a quarter only if the 16 ns row were counted for free.
    durations = np.array([49.0, 22.0, 49.0, 16.0])
    batch = replace(
        batch,
        end_ns=durations,
        tracks=tuple(replace(track, duration_ns=durations) for track in batch.tracks),
    )
    with closing(source), closing(Engine(1, backend="cpu")) as engine:
        result = segment_routing.evolve(
            engine, source, (batch,), telemetry=True, families=("floquet", "dop853")
        )
    assert result.paths.point_members["floquet"] == (0, 2)
    assert result.paths.point_members["dop853"] == (1, 3)
    assert result.paths.routing["floquet"].rejected_rows == 2
    assert result.paths.guard_failed_by_family == {}


def _pulsed_stark_plateau(*, grouped_bath: bool = False):
    source, batch = _stark_plateau(2, 35.0, _cold_input(), grouped_bath=grouped_bath)
    pulse = replace(
        drive_track(
            batch, EnvelopeSpec("constant"), frequency=0.13, gain=0.4, port="probe"
        ),
        duration_ns=np.full(2, 35.0),
        amplitude=np.array([1e-7, 0.4]),
    )
    return source, replace(batch, tracks=(pulse, *batch.tracks))


@pytest.mark.parametrize(
    ("families", "workers", "grouped_bath"),
    [
        (None, 1, False),
        (("floquet", "dop853"), 2, False),
        (("floquet", "dop853"), 2, True),
    ],
    ids=["default-batch", "allowlist-workers", "grouped-bath"],
)
def test_stark_plateau_reselects_only_the_timeline_heated_by_its_pulse(
    families: tuple[str, ...] | None,
    workers: int,
    grouped_bath: bool,
) -> None:
    source, batch = _pulsed_stark_plateau(grouped_bath=grouped_bath)
    routes = {
        segment_routing.RowKey(0, point, 0): segment_routing.Use("dop853")
        for point in range(2)
    }
    budget = 1e-3
    capture = CaptureBuffer()
    with (
        closing(source),
        closing(Engine(workers, chunks_per_worker=1, backend="cpu")) as engine,
    ):
        result = segment_routing.evolve(
            engine,
            source,
            (batch,),
            budget=budget,
            routes=routes,
            telemetry=True,
            families=families,
            capture=capture,
        )
        assert result.paths.segments_by_kernel == {"floquet": 1, "dop853": 3}
        assert result.paths.point_members["floquet"] == (0,)
        assert result.paths.reselected_by_family == {"floquet": 1}
        assert result.paths.routing["floquet"].rejected_rows == 1
        assert result.paths.guard_failed_by_family == {}
        reference = interaction_reference(source, batch, max_step_ns=1.0)
    errors = np.linalg.svd(result.densities - reference.density, compute_uv=False).sum(
        axis=1
    )
    np.testing.assert_array_less(errors, budget)
    events = read_capture_metadata(capture.records[0])["routes"]
    plateau_decisions = sorted(
        (event["point"], event["family"], event["candidates"][0]["guard"])
        for event in events
        if event["round"] == "worker" and event["segment"] == 1
    )
    assert plateau_decisions == [(0, "floquet", "accepted"), (1, "dop853", "rejected")]


@pytest.mark.parametrize("mode", ["checked", "unchecked", "allowlist"])
def test_hot_plateau_with_no_other_candidate_plays_as_requested(mode: str) -> None:
    source, batch = _stark_plateau(1, 0.0, np.diag([0.5, 0.4, 0.1]).astype(complex))
    batch = replace(batch, segment_boundaries=((0.01,),))
    routes = {segment_routing.RowKey(0, 0, 0): segment_routing.Use("floquet")}
    families = ("floquet",) if mode == "allowlist" else None
    if mode != "allowlist":
        routes[segment_routing.RowKey(0, 0, 1)] = segment_routing.Use(
            "floquet", check_guard=mode == "checked"
        )
    capture = CaptureBuffer()
    with (
        closing(source),
        closing(Engine(1, backend="cpu")) as engine,
        warnings.catch_warnings(record=True) as observed,
    ):
        warnings.simplefilter("always")
        result = segment_routing.evolve(
            engine,
            source,
            (batch,),
            families=families,
            routes=routes,
            telemetry=True,
            capture=capture,
        )
    assert result.paths.segments_by_kernel == {"floquet": 2}
    assert not result.paths.reselected_by_family
    assert not result.paths.exceeded_by_kernel
    if mode == "unchecked":
        assert not observed
        assert not result.paths.guard_failed_by_family
        assert result.paths.guard_unchecked_by_family == {"floquet": 1}
        assert result.paths.routing["floquet"].rejected_rows == 0
    else:
        assert len(observed) == 1
        assert observed[0].category is RuntimeWarning
        assert "floquet: 1" in str(observed[0].message)
        assert result.paths.guard_failed_by_family == {"floquet": 1}
        assert not result.paths.guard_unchecked_by_family
        assert result.paths.routing["floquet"].rejected_rows == 1
        events = read_capture_metadata(capture.records[0])["routes"]
        (live,) = [
            event
            for event in events
            if event["segment"] == 1
            and event["round"] == "worker"
            and event["family"] == "floquet"
        ]
        assert live["candidates"] == [{"family": "floquet", "guard": "rejected"}]


@pytest.mark.parametrize(
    ("point_count", "grouped_bath"),
    [(1, False), (2, False), (2, True)],
    ids=["local-key", "shared-key", "grouped-bath"],
)
def test_inspect_pulsed_stark_plateau_waits_for_live_density(
    point_count: int, grouped_bath: bool
) -> None:
    source, batch = _pulsed_stark_plateau(grouped_bath=grouped_bath)
    batch = batch.select_points(range(point_count))
    # Unlike evolve with an explicit DOP853 pin, inspection needs an allowed
    # single-tone candidate for the heating pulse before it can reach the plateau.
    families = ("t6", "floquet", "dop853") if grouped_bath else None
    with closing(source), closing(Engine(1, backend="cpu")) as engine:
        inspection = segment_routing.inspect_dispatch(
            engine, source, (batch,), families=families
        )
    plateaus = [row for row in inspection.rows if row.key.segment_index == 1]
    assert len(plateaus) == point_count
    for row in plateaus:
        assert row.status == "needs_state"
        assert row.family is None
        (floquet,) = [
            candidate for candidate in row.candidates if candidate.family == "floquet"
        ]
        assert floquet.guard == "deferred"


def test_floquet_sidebands_preserve_common_jump_coherence() -> None:
    # |gg>, |ge>, |eg>, |ee>: two near-resonant circular tones drive the
    # first qubit. Relaxation of the spectator groups the 1→0 and 3→2 lines.
    lowering = np.zeros((4, 4), complex)
    lowering[0, 2], lowering[1, 3] = 0.01, 0.01j
    x = lowering + lowering.conj().T
    y = 1j * (lowering - lowering.conj().T)
    rates = np.zeros((4, 4))
    rates[0, 1] = rates[2, 3] = 0.004
    amplitude = np.sqrt(rates[0, 1])
    # The jump phases differ from the drive phases, so the bath is not
    # invariant under Stark dressing. Small dressed splittings keep these
    # oscillating terms near resonance instead of relying on k=0 playback.
    model = SecularModel(
        (0,),
        "sideband-spectator-relaxation",
        np.array([0.0, 0.05, 0.254, 0.304]),
        np.eye(4, dtype=complex),
        (SecularDrive("stark", x, y), SecularDrive("probe", x, y)),
        rates,
        np.zeros_like(rates),
        coherence_groups=(((0, 1, complex(amplitude)), (2, 3, -1j * amplitude)),),
    )
    batch = timeline(1, 32.0)
    envelope = EnvelopeSpec("constant")
    tracks = (
        drive_track(batch, envelope, frequency=0.25, gain=0.2, port="stark"),
        drive_track(batch, envelope, frequency=0.252, gain=0.005, port="probe"),
    )
    batch = replace(batch, tracks=tracks)
    with (
        closing(Engine(1, backend="cpu")) as engine,
        closing(coherent_source(model)) as source,
        closing(coherent_source(replace(model, coherence_groups=()))) as split,
    ):
        result = segment_routing.evolve(engine, source, (batch,), families=("floquet",))
        reference = converged_reference(source, batch)
        split_reference = converged_reference(split, batch)
    assert result.paths.segments_by_kernel == {"floquet": 1}
    assert not result.paths.guard_failed_by_family
    assert not result.paths.guard_unchecked_by_family
    assert density_error(reference.density, split_reference.density) > 2e-3
    assert density_error(result.densities, reference.density) <= 1e-3


def test_refused_prefix_frame_keeps_deferred_sideband_candidates() -> None:
    case = prefix_deferred_case("sideband", prefix_duration_ns=16000.0)
    with (
        closing(case.source),
        closing(Engine(1)) as engine,
    ):
        result = segment_routing.evolve(
            engine,
            case.source,
            (case.batch,),
            telemetry=True,
            families=("floquet", "t6", "dop853"),
        )
    assert result.paths.routing["floquet"].prepare_builds == 2
    assert result.paths.routing["floquet"].rejected_rows == 1
    assert result.paths.segments_by_kernel["floquet"] == 2
