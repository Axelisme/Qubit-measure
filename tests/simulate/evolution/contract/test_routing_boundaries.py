"""Engine routing boundaries separate dispatch costs from numerical admission."""

from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.simulate import routing
from zcu_tools.simulate.evolution import (
    CaptureBuffer,
    Engine,
    EnvelopeSpec,
    NoValidKernel,
    read_capture_metadata,
)

from .accuracy_cases import (
    AccuracyCase,
    accuracy_case,
    coherent_source,
    drive_track,
    linear_drive_model,
    timeline,
)
from .reference import converged_reference, density_error


def _joint_gate_case(count: int, duration_ns: float = 1.5) -> AccuracyCase:
    case = accuracy_case("joint_gate_inventory")
    batch = timeline(count, duration_ns)
    tracks = tuple(
        replace(
            drive_track(
                batch,
                replace(
                    track.envelopes[0],
                    sample_ns=track.envelopes[0].sample_ns * (duration_ns / 1.5),
                ),
                frequency=float(track.frequency_ghz[0]),
                gain=float(track.amplitude[0]),
                port=track.port,
            ),
            phase_rad=np.full(count, track.phase_rad[0]),
        )
        for track in case.batch.tracks
    )
    return replace(case, batch=replace(batch, tracks=tracks))


@pytest.mark.parametrize("count", [19, 20])
def test_sampled_multitone_admission_is_independent_of_reuse(count: int) -> None:
    case = _joint_gate_case(count)
    reference = converged_reference(case.source, case.batch)
    with closing(Engine(1, backend="cpu")) as engine:
        result = routing.evolve(
            engine,
            case.source,
            (case.batch,),
            telemetry=True,
            families=("multitone_rwa",),
        )
    assert result.paths.segments_by_kernel == {"multitone_rwa": count}
    assert result.paths.routing["multitone_rwa"].admission_rows == 1
    assert density_error(result.densities, reference.density) <= 2e-3

    with closing(Engine(1, backend="cpu")) as engine:
        result = routing.evolve(engine, case.source, (case.batch,))
    assert density_error(result.densities, reference.density) <= 2e-3


def _dense_sampled_pair(count: int) -> AccuracyCase:
    case = _joint_gate_case(count)
    knots = np.linspace(0.0, 1.5, 17)
    tracks = tuple(
        replace(
            track,
            envelopes=(
                EnvelopeSpec("sampled", track.envelopes[0].values(knots), knots),
            ),
        )
        for track in case.batch.tracks
    )
    return replace(case, batch=replace(case.batch, tracks=tracks))


_STEP9_FAMILIES = ("multitone_rwa", "common_frame", "dop853")


@pytest.mark.parametrize("count", [1, 64], ids=["unamortized", "amortized"])
def test_sampled_multitone_prices_the_evolve_local_probe(count: int) -> None:
    # At one CPU worker, RWA is about 135 us/row plus a 614 us probe.
    # Offered, admitted common frame costs more than the 167 us/row DP5(4)
    # estimate. The prices cross near 19 rows; 64 amortize with about 14% margin,
    # while one row cannot repay even the probe.
    case = _dense_sampled_pair(count)
    batch = case.batch
    # Exercise the established scale without the new gate competitor.
    with (
        closing(case.source),
        closing(Engine(1, backend="cpu")) as engine,
    ):
        reference = converged_reference(case.source, batch)
        for _ in range(2):
            result = routing.evolve(
                engine, case.source, (batch,), telemetry=True, families=_STEP9_FAMILIES
            )
            routes = result.paths.segments_by_kernel
            if count == 1:
                assert routes in ({"common_frame": count}, {"dop853": count})
                rwa = result.paths.routing.get("multitone_rwa")
                assert rwa is None or rwa.admission_rows == 0
            else:
                assert routes == {"multitone_rwa": count}
                assert result.paths.routing["multitone_rwa"].admission_rows > 0
            assert density_error(result.densities, reference.density) <= 2e-3


def test_sampled_amplitude_groups_do_not_share_probe_costs() -> None:
    # Use the same 64-row side of the cost boundary and keep the phase-shifted
    # row in its own group, even though common frame shares a coefficient key.
    case = _dense_sampled_pair(65)
    first, second = case.batch.tracks
    phases = first.phase_rad.copy()
    phases[8] += 0.4
    batch = replace(case.batch, tracks=(replace(first, phase_rad=phases), second))
    capture = CaptureBuffer()
    with (
        closing(case.source),
        closing(Engine(1, backend="cpu")) as engine,
    ):
        inspection = routing.inspect_dispatch(
            engine, case.source, (batch,), families=_STEP9_FAMILIES
        )
        isolated = inspection.rows[8]
        assert isolated.family in {"common_frame", "dop853"}
        assert "multitone_rwa" not in {
            candidate.family for candidate in isolated.candidates
        }
        assert {row.family for row in inspection.rows[:8] + inspection.rows[9:]} == {
            "multitone_rwa"
        }
        result = routing.evolve(
            engine,
            case.source,
            (batch,),
            telemetry=True,
            capture=capture,
            families=_STEP9_FAMILIES,
        )
    assert result.paths.segments_by_kernel == {"multitone_rwa": 64, isolated.family: 1}
    rwa = result.paths.routing["multitone_rwa"]
    assert rwa.admission_rows == 1
    assert rwa.rejected_rows == 0
    admitted, skipped = read_capture_metadata(capture.records[0])[
        "sampled_rwa_admissions"
    ]
    assert admitted["decision"] == "accepted"
    assert [row["point"] for row in admitted["rows"]] == [*range(8), *range(9, 65)]
    (spot,) = admitted["spots"]
    assert (spot["batch"], spot["point"], spot["segment"]) == (0, 0, 0)
    error = spot["max_density_error"]
    assert error is not None and 0 < error <= 1e-4
    assert skipped == {
        "rows": [{"batch": 0, "point": 8, "segment": 0}],
        "decision": "cost_skipped",
        "spots": [{"batch": 0, "point": 8, "segment": 0, "max_density_error": None}],
    }


def _rwa_ineligible_gate_case() -> AccuracyCase:
    case = _joint_gate_case(1)
    first, second = case.batch.tracks
    second = replace(second, frequency_ghz=np.array([0.03]))
    return replace(case, batch=replace(case.batch, tracks=(first, second)))


def test_whitelisted_multitone_gate_keeps_numerical_fallback() -> None:
    """The gate executes when the other whitelisted family is ineligible."""
    count = 1
    case = _rwa_ineligible_gate_case()
    reference = converged_reference(case.source, case.batch)
    with closing(Engine(1)) as engine:
        result = routing.evolve(
            engine,
            case.source,
            (case.batch,),
            families=("multitone_rwa", "multitone_gate"),
        )
    assert result.paths.segments_by_kernel == {"multitone_gate": count}
    assert density_error(result.densities, reference.density) <= 2e-3


def test_shared_sampled_common_frame_without_gate_in_cold_and_warm_history() -> None:
    shared = _joint_gate_case(20)
    shared_reference = converged_reference(shared.source, shared.batch)
    with (
        closing(shared.source),
        closing(Engine(1, backend="cpu")) as engine,
    ):
        for _ in range(2):
            result = routing.evolve(
                engine, shared.source, (shared.batch,), families=_STEP9_FAMILIES
            )
            assert result.paths.segments_by_kernel == {"common_frame": 20}
            assert density_error(result.densities, shared_reference.density) <= 2e-3


def test_shared_sampled_gate_beats_an_admitted_original_common_frame() -> None:
    case = _joint_gate_case(20)
    with closing(case.source), closing(Engine(1, backend="cpu")) as engine:
        query = routing.inspect_dispatch(engine, case.source, (case.batch,))
    assert {row.family for row in query.rows} == {"multitone_gate"}


def test_pinned_multitone_gate_below_cost_break_even() -> None:
    """A structurally eligible gate can be pinned; RWA still checks its carriers."""
    case = _rwa_ineligible_gate_case()
    with closing(Engine(1)) as engine:
        routing.evolve(engine, case.source, (case.batch,))
    reference = converged_reference(case.source, case.batch)
    with closing(Engine(1)) as engine:
        result = routing.evolve(
            engine, case.source, (case.batch,), families=("multitone_gate",)
        )
    assert result.paths.segments_by_kernel == {"multitone_gate": 1}
    assert density_error(result.densities, reference.density) <= 2e-3
    with (
        closing(Engine(1)) as engine,
        pytest.raises(NoValidKernel) as rejected,
    ):
        routing.evolve(engine, case.source, (case.batch,), families=("multitone_rwa",))
    assert rejected.value.domain == "multiple"
    assert rejected.value.attempted == ("multitone_rwa",)


# These inventories check losses far below cold break-even. Tests observe
# dispatch rather than pricing the key.
@pytest.mark.parametrize("count", [1, 10, 20])
def test_short_inventory_skips_unprofitable_gate_before_guard(count: int) -> None:
    """Twenty uses cannot repay a full-drive phase build."""
    case = _joint_gate_case(count)
    with closing(Engine(1)) as engine:
        query = routing.inspect_dispatch(
            engine, case.source, (case.batch,), families=("multitone_gate", "dop853")
        )
    assert len(query.rows) == count
    for row in query.rows:
        assert row.family == "dop853"
        assert {c.family: c.guard for c in row.candidates} == {
            "dop853": "accepted",
            "multitone_gate": "untested_after_short_circuit",
        }


# At this pulse length enough reuse can beat the direct price even after
# including playback. Keep the 1.5 ns geometry for the common-frame contract.
_PRICE_CASE_DURATION_NS = 6.0
_PROFITABLE_GATE_USES = 768


@pytest.mark.parametrize("prior_gate_use", [False, True], ids=["cold", "warm"])
def test_short_reuse_loses_to_dop853_without_building_gate(
    prior_gate_use: bool,
) -> None:
    """Short reuse does not repay a cold build, even after prior gate execution."""
    # This key used to win at 64 uses when the direct competitor was overpriced.
    count = 64
    case = _joint_gate_case(count, _PRICE_CASE_DURATION_NS)
    with (
        closing(case.source) as source,
        closing(Engine(1)) as engine,
    ):
        if prior_gate_use:
            long = _joint_gate_case(
                _PROFITABLE_GATE_USES, _PRICE_CASE_DURATION_NS
            ).batch
            previous = routing.evolve(
                engine, source, (long,), families=("multitone_gate", "dop853")
            )
            assert previous.paths.segments_by_kernel == {
                "multitone_gate": _PROFITABLE_GATE_USES
            }
        query = routing.inspect_dispatch(
            engine, source, (case.batch,), families=("multitone_gate", "dop853")
        )
        result = routing.evolve(
            engine,
            source,
            (case.batch,),
            telemetry=True,
            families=("multitone_gate", "dop853"),
        )
    assert len(query.rows) == count
    for row in query.rows:
        assert row.family == "dop853"
        assert {c.family: c.guard for c in row.candidates} == {
            "dop853": "accepted",
            "multitone_gate": "untested_after_short_circuit",
        }
    assert result.paths.segments_by_kernel == {"dop853": count}
    gate = result.paths.routing.get("multitone_gate")
    assert gate is None or gate.prepare_key_builds == 0


@pytest.mark.parametrize(
    ("duration", "count", "status", "family"),
    [
        pytest.param(25.0, 160, "selected", "dop853", id="short-direct-wins"),
        pytest.param(
            25.0, 205, "selected", "dop853", id="short-more-reuse-still-direct"
        ),
        pytest.param(
            100.0, 60, "selected", "multitone_gate", id="long-less-reuse-gate"
        ),
        pytest.param(100.0, 100, "selected", "multitone_gate", id="long-gate"),
    ],
)
def test_gate_direct_price_compares_short_and_long_reuse(
    duration: float, count: int, status: str, family: str | None
) -> None:
    """Short reuse loses on price; longer rows can justify offering the gate."""
    case = _joint_gate_case(1, duration)
    envelope = EnvelopeSpec(
        "sampled",
        np.array([0.2, 1, 0.3], complex),
        np.array([0.0, duration / 2, duration]),
    )
    # Inspection selects from the complete inventory without building the gate
    # or integrating any density.
    work = replace(
        case.batch,
        end_ns=np.array([count * duration]),
        tracks=tuple(
            replace(track, start_ns=np.array([index * duration]), envelopes=(envelope,))
            for index in range(count)
            for track in case.batch.tracks
        ),
    )
    with (
        closing(case.source) as source,
        closing(Engine(1, backend="cpu")) as engine,
    ):
        query = routing.inspect_dispatch(
            engine, source, (work,), families=("multitone_gate", "dop853")
        )
    assert len(query.rows) == count
    assert {(row.status, row.family) for row in query.rows} == {(status, family)}


@pytest.mark.parametrize("shared", [False, True])
def test_profitable_gate_is_offered_using_complete_inventory(shared: bool) -> None:
    """Both local and shared gate keys can be selected before preparation."""
    count = _PROFITABLE_GATE_USES
    duration = _PRICE_CASE_DURATION_NS
    case = _joint_gate_case(count if shared else 1, duration)
    work = case.batch
    if not shared:
        work = replace(
            work,
            end_ns=np.array([count * duration]),
            tracks=tuple(
                replace(track, start_ns=np.array([index * duration]))
                for index in range(count)
                for track in work.tracks
            ),
        )
    with closing(Engine(1)) as engine:
        query = routing.inspect_dispatch(
            engine, case.source, (work,), families=("multitone_gate", "dop853")
        )
    assert len(query.rows) == count
    for row in query.rows:
        assert row.status == "selected"
        assert row.family == "multitone_gate"
        assert row.candidates[0].guard == "accepted"


def test_profitable_gate_reuse_pays_only_its_own_build() -> None:
    """Frequent reuse can repay one cold build, but not a distinct key's build."""
    count = _PROFITABLE_GATE_USES
    case = _joint_gate_case(count, _PRICE_CASE_DURATION_NS)
    rare = _joint_gate_case(1, _PRICE_CASE_DURATION_NS).batch
    rare = replace(
        rare,
        points=np.array([count]),
        tracks=tuple(
            replace(track, amplitude=track.amplitude * 1.1) for track in rare.tracks
        ),
    )
    with closing(Engine(1)) as engine:
        result = routing.evolve(
            engine,
            case.source,
            (case.batch, rare),
            telemetry=True,
            families=("multitone_gate", "dop853"),
        )
        query = routing.inspect_dispatch(
            engine,
            case.source,
            (case.batch, rare),
            families=("multitone_gate", "dop853"),
        )
    assert result.paths.segments_by_kernel == {"multitone_gate": count, "dop853": 1}
    assert result.paths.routing["multitone_gate"].prepare_key_builds == 1
    rare_rows = [row for row in query.rows if row.key.batch_index == 1]
    assert len(rare_rows) == 1
    assert rare_rows[0].family == "dop853"
    assert {c.family: c.guard for c in rare_rows[0].candidates} == {
        "dop853": "accepted",
        "multitone_gate": "untested_after_short_circuit",
    }


def _carrier_case(frequency: float) -> AccuracyCase:
    # Near-resonant strength excludes weak-drive Dyson above the boundary.
    model = replace(linear_drive_model(), energies_ghz=np.array([0.0, 0.05]))
    batch = timeline(2, 1.0)
    batch = replace(
        batch,
        tracks=(
            drive_track(batch, EnvelopeSpec("constant"), frequency=frequency, gain=20),
        ),
    )
    return AccuracyCase("carrier_boundary", coherent_source(model), batch, ())


@pytest.mark.parametrize(
    "frequency,family",
    [
        (sign * carrier, family)
        for sign in (1, -1)
        for carrier, family in (
            (0.029999, "slow_envelope"),
            (0.03, "floquet_period"),
            (0.030001, "floquet_period"),
        )
    ],
)
def test_default_absolute_carrier_boundary(frequency: float, family: str) -> None:
    case = _carrier_case(frequency)
    reference = converged_reference(case.source, case.batch)
    with closing(Engine(1)) as engine:
        result = routing.evolve(engine, case.source, (case.batch,))
    assert dict(result.paths.segments_by_kernel) == {family: 2}
    assert density_error(result.densities, reference.density) <= 2e-3


def test_pinned_slow_envelope_rejects_exact_carrier_boundary() -> None:
    for frequency in (0.03, -0.03):
        case = _carrier_case(frequency)
        with (
            closing(Engine(1)) as engine,
            pytest.raises(RuntimeError, match=r"domain plateau: points \[0, 1\]"),
        ):
            routing.evolve(
                engine, case.source, (case.batch,), families=("slow_envelope",)
            )
