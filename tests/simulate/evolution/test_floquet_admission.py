"""Public Engine Floquet admission, fallback routing and full-density checks."""

import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from zcu_tools.simulate import routing as segment_routing
from zcu_tools.simulate.evolution import (
    Engine,
    EnvelopeSpec,
    ModelSource,
    NoValidKernel,
)

from .contract.accuracy_cases import drive_track, timeline
from .contract.floquet_cases import floquet_case, prefix_deferred_case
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
