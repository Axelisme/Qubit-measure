"""Sampled RWA prices OpenCL only when its independent endpoints could win."""

from contextlib import closing
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from zcu_tools.simulate import routing
from zcu_tools.simulate.evolution import (
    CaptureBuffer,
    Engine,
    EnvelopeSpec,
    read_capture_metadata,
)

from .accuracy_cases import (
    AccuracyCase,
    accuracy_case,
    coherent_source,
    drive_track,
    timeline,
)


def _stub_device(
    monkeypatch: pytest.MonkeyPatch, *, available: bool, execute: bool = False
) -> list[str]:
    # Device discovery has no public injection point. Stub the external device,
    # not the backend state, wave prices, guard, or any dispatch decisions.
    from zcu_tools.simulate.evolution.kernels import _dop853_opencl

    events: list[str] = []

    class Device:
        execution_device = "opencl:stub/driver/kernel/pyopencl"

        def check_device(self) -> None:
            events.append("check")
            if not available:
                raise RuntimeError("No OpenCL device in this test")

        def cached_build_failure(self, dimension: int, *, dp54: bool) -> None:
            events.append("cached")

        def compile_variant(self, dimension: int, *, dp54: bool) -> str | None:
            events.append("compile")
            return None if execute else "no point program in the test device"

        def advance(
            self,
            data: object,
            row_models: object,
            states: np.ndarray,
            budget: float,
            *,
            dp54: bool,
        ) -> np.ndarray:
            # Only the selected execution lane is under test, not device numerics.
            return states.copy()

        def close(self) -> None:
            pass

    monkeypatch.setattr(_dop853_opencl, "OpenCLDOP853", Device)
    return events


def _sampled_pair(
    case: AccuracyCase, count: int, duration: float, knots: int
) -> AccuracyCase:
    batch = timeline(count, duration)
    envelope = EnvelopeSpec(
        "sampled",
        np.linspace(0.8, 1.0, knots).astype(complex),
        np.linspace(0.0, duration, knots),
    )
    tracks = tuple(
        replace(
            drive_track(
                batch,
                envelope,
                frequency=float(track.frequency_ghz[0]),
                gain=float(track.amplitude[0]),
                port=track.port,
            ),
            phase_rad=np.full(count, track.phase_rad[0]),
        )
        for track in case.batch.tracks
    )
    return replace(case, batch=replace(batch, tracks=tracks))


def _long_sampled_pair(count: int = 12) -> AccuracyCase:
    return _sampled_pair(accuracy_case("joint_gate_inventory"), count, 100.0, 200)


@pytest.mark.parametrize(
    ("neighbor", "expected"),
    [("plateau", "dop853"), ("direct", "multitone_rwa"), ("pending", "multitone_rwa")],
)
def test_sampled_opencl_price_respects_adjacent_routes(
    monkeypatch: pytest.MonkeyPatch, neighbor: str, expected: str
) -> None:
    events = _stub_device(monkeypatch, available=True)
    case = _long_sampled_pair()
    count = len(case.batch.points)
    first = case.batch.tracks[0]
    if neighbor == "pending":
        # One distinct phase per endpoint prevents the later groups from sharing
        # their own price. They have not been routed when the first group prices.
        tail = tuple(
            replace(
                t, start_ns=np.full(count, 100.0), phase_rad=np.linspace(0, 1, count)
            )
            for t in case.batch.tracks
        )
        tracks = (*case.batch.tracks, *tail)
        end, sampled_segment = 200.0, 0
        neighbor_family = "dop853"
    else:
        frequency = (
            first.frequency_ghz if neighbor == "plateau" else np.full(count, 0.01)
        )
        leading = replace(
            first,
            duration_ns=np.full(count, 8.0),
            frequency_ghz=frequency,
            envelopes=(EnvelopeSpec("constant"),),
        )
        tracks = (
            leading,
            *(replace(t, start_ns=np.full(count, 8.0)) for t in case.batch.tracks),
        )
        end, sampled_segment = 108.0, 1
        neighbor_family = "single_tone_rwa" if neighbor == "plateau" else "dop853"
    batch = replace(case.batch, end_ns=np.full(count, end), tracks=tracks)
    families = ("single_tone_rwa", "multitone_rwa", "dop853")
    with (
        closing(case.source),
        closing(Engine(1, backend="cpu")) as cpu,
        closing(Engine(1, backend="auto")) as auto,
    ):
        for engine, family in ((cpu, "multitone_rwa"), (auto, expected)):
            query = routing.inspect_dispatch(
                engine, case.source, (batch,), families=families
            )
            assert {row.family for row in query.rows[1 - sampled_segment :: 2]} == {
                neighbor_family
            }
            assert {row.family for row in query.rows[sampled_segment::2]} == {family}
    assert events == (["check", "cached"] if neighbor == "plateau" else [])


@pytest.mark.parametrize("available", [False, True], ids=["cpu-only", "gpu-available"])
def test_sampled_price_queries_reuse_only_a_decisive_device_check(
    monkeypatch: pytest.MonkeyPatch, available: bool
) -> None:
    events = _stub_device(monkeypatch, available=available)
    case = _long_sampled_pair()
    batch = case.batch
    count = len(batch.points)
    envelope = batch.tracks[0].envelopes[0]
    families = ("multitone_rwa", "common_frame", "dop853")
    with (
        closing(case.source),
        closing(Engine(1, backend="cpu")) as cpu,
        closing(Engine(1, backend="auto")) as auto,
        closing(Engine(1, backend="auto")) as default,
    ):
        assert {
            row.family
            for row in routing.inspect_dispatch(
                cpu, case.source, (batch,), families=families
            ).rows
        } == {"multitone_rwa"}
        # One consumer cannot repay even its CPU probe. A device cannot alter
        # the family, so the query does not check hardware for this smaller group.
        small = timeline(1, 100.0)
        small = replace(
            small,
            tracks=tuple(
                drive_track(
                    small,
                    envelope,
                    port=t.port,
                    frequency=float(t.frequency_ghz[0]),
                    gain=float(t.amplitude[0]),
                )
                for t in batch.tracks
            ),
        )
        assert (
            routing.inspect_dispatch(auto, case.source, (small,), families=families)
            .rows[0]
            .family
            == "dop853"
        )
        assert (
            routing.inspect_dispatch(default, case.source, (small,)).rows[0].family
            == "dop853"
        )
        assert not events
        expected = "dop853" if available else "multitone_rwa"
        for _ in range(2):
            query = routing.inspect_dispatch(
                auto, case.source, (batch,), families=families
            )
            assert {row.family for row in query.rows} == {expected}
        assert events == (["check", "cached"] if available else ["check"])
        result = routing.evolve(auto, case.source, (batch,), families=families)
        assert result.paths.segments_by_kernel == {expected: count}
        assert events.count("check") == 1


@pytest.mark.parametrize("with_single", [False, True])
def test_duplicate_cpu_wave_does_not_probe_an_uncompetitive_device(
    monkeypatch: pytest.MonkeyPatch, with_single: bool
) -> None:
    events = _stub_device(monkeypatch, available=True)
    # Enough uses to repay a gate at per-row prices. A separate single tone
    # cannot join the GPU wave or change the cost of one shared CPU solve.
    case = _sampled_pair(accuracy_case("joint_gate_inventory"), 40, 100.0, 3)
    batches = [case.batch]
    if with_single:
        single = case.batch.select_points((0,))
        batches.append(replace(single, points=np.array([40]), tracks=single.tracks[:1]))
    families = ("multitone_gate", "multitone_rwa", "dop853")
    with closing(case.source), closing(Engine(4, backend="auto")) as engine:
        query = routing.inspect_dispatch(
            engine, case.source, batches, families=families
        )
    assert {row.family for row in query.rows} == {"dop853"}
    assert not events


@pytest.mark.parametrize(
    ("count", "knots", "workers", "idle_ns"),
    [(41, 3, 4, 0.0), (33, 400, 5, 0.0), (33, 400, 5, 8.0)],
)
def test_pinned_direct_peer_participates_in_the_first_cpu_wave(
    monkeypatch: pytest.MonkeyPatch,
    count: int,
    knots: int,
    workers: int,
    idle_ns: float,
) -> None:
    events = _stub_device(monkeypatch, available=True, execute=True)
    case = _sampled_pair(accuracy_case("joint_gate_inventory"), count, 100.0, knots)
    # The last phase is pinned. At 33 rows it adds a second GPU batch,
    # even if its timeline needs to run t4 before joining the first wave.
    last = case.batch.points == case.batch.points[-1]
    delay = last * idle_ns
    tracks = tuple(
        replace(track, start_ns=delay, phase_rad=np.where(last, 1.4, track.phase_rad))
        for track in case.batch.tracks
    )
    batch = replace(case.batch, tracks=tracks, end_ns=case.batch.end_ns + delay)
    pin = routing.RowKey(0, int(batch.points[-1]), int(idle_ns > 0))
    with closing(case.source), closing(Engine(workers, backend="auto")) as engine:
        result = routing.evolve(
            engine,
            case.source,
            (batch,),
            families=("multitone_gate", "multitone_rwa", "dop853", "t4"),
            routes={pin: routing.Use("dop853")},
            telemetry=True,
        )
    expected = {"dop853": count}
    if idle_ns:
        expected["t4"] = 1
    assert result.paths.segments_by_kernel == expected
    assert "compile" not in events
    direct = result.paths.routing["dop853"]
    assert direct.dp54_rows + direct.dop853_rows == 2
    assert direct.opencl_rows == 0


def test_unavailable_device_keeps_the_shared_cpu_price(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _sampled_pair(accuracy_case("joint_gate_inventory"), 32, 100.0, 400)
    families = ("multitone_gate", "multitone_rwa", "dop853")
    with closing(case.source):
        # A working device would keep this group in the original GPU competition.
        _stub_device(monkeypatch, available=True)
        with closing(Engine(5, backend="auto")) as engine:
            query = routing.inspect_dispatch(
                engine, case.source, (case.batch,), families=families
            )
            assert {row.family for row in query.rows} == {"multitone_rwa"}

        events = _stub_device(monkeypatch, available=False)
        for backend in ("cpu", "auto"):
            with closing(Engine(5, backend=backend)) as engine:
                result = routing.evolve(
                    engine,
                    case.source,
                    (case.batch,),
                    families=families,
                    telemetry=True,
                )
                assert result.paths.segments_by_kernel == {"dop853": 32}
                direct = result.paths.routing["dop853"]
                assert direct.dp54_rows + direct.dop853_rows == 1
                assert direct.opencl_rows == 0
        assert events == ["check"]


def test_rwa_tail_releases_the_initial_wave_for_gpu_pricing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_device(monkeypatch, available=True)
    case = _sampled_pair(accuracy_case("joint_gate_inventory"), 40, 100.0, 3)
    # Twelve independent peers put the tail in the GPU competition. Once
    # RWA wins that group, the first forty rows no longer form direct chains.
    tail = _sampled_pair(case, 52, 100.0, 200).batch
    peers = tail.select_points(tuple(range(40, 52)))
    following = tuple(
        replace(t, start_ns=case.batch.end_ns, phase_reference_ns=Fraction(100))
        for t in tail.select_points(tuple(range(40))).tracks
    )
    batch = replace(
        case.batch,
        end_ns=case.batch.end_ns + 100,
        tracks=(*case.batch.tracks, *following),
    )
    families = ("multitone_gate", "multitone_rwa", "dop853")
    with closing(case.source), closing(Engine(1, backend="auto")) as engine:
        query = routing.inspect_dispatch(
            engine, case.source, (batch, peers), families=families
        )
    assert {row.family for row in query.rows[1:80:2]} == {"multitone_rwa"}
    assert {row.family for row in query.rows[:80:2]} == {"multitone_gate"}


def test_default_eligible_opencl_wave_keeps_the_original_gpu_competition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _stub_device(monkeypatch, available=True)
    case = _long_sampled_pair(160)
    # Keep a shared gate key but make the direct endpoints distinct.
    initial = np.repeat(case.source.initial_density[None], 160, axis=0)
    initial[0] = 0.0
    initial[0, 0, 0] = 1.0
    case = replace(
        case,
        batch=replace(case.batch, start_ns=np.zeros(160), initial_densities=initial),
    )
    with (
        closing(case.source),
        closing(Engine(1, backend="cpu")) as cpu,
        closing(Engine(1, backend="auto")) as auto,
    ):
        cpu_query = routing.inspect_dispatch(cpu, case.source, (case.batch,))
        gpu_query = routing.inspect_dispatch(auto, case.source, (case.batch,))
    assert {row.family for row in cpu_query.rows} == {"multitone_gate"}
    assert {row.family for row in gpu_query.rows} == {"dop853"}
    assert events == ["check", "cached"]


def test_gate_offer_does_not_rebuild_a_refused_common_frame_on_gpu_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_device(monkeypatch, available=True, execute=True)
    case = _sampled_pair(accuracy_case("cheap_sampled_nearby"), 24, 384.0, 30)
    with closing(case.source):
        model = case.source.model((0,))
    # Linear drive and dephasing put the batch beyond common-frame admission,
    # without removing its cold price offer or its independent direct endpoints.
    model = replace(
        model,
        drives=tuple(
            replace(d, quadrature_ghz=np.zeros_like(d.quadrature_ghz))
            for d in model.drives
        ),
        dephasing_per_ns=2 * (np.ones((3, 3)) - np.eye(3)),
    )
    tracks = tuple(replace(t, amplitude=40 * t.amplitude) for t in case.batch.tracks)
    batch = replace(case.batch, tracks=tracks)
    legacy = ("multitone_rwa", "common_frame", "dop853")
    with closing(coherent_source(model)) as source:
        for families in (legacy, (*legacy, "multitone_gate")):
            with closing(Engine(1, backend="auto")) as engine:
                paths = routing.evolve(
                    engine, source, (batch,), telemetry=True, families=families
                ).paths
            assert paths.routing["dop853"].opencl_rows == 24
            assert paths.routing["common_frame"].prepare_builds == 1


@pytest.mark.parametrize("available", [True, False], ids=["gpu", "cpu-fallback"])
def test_gpu_consumers_do_not_repay_the_cpu_prefix_gate(
    monkeypatch: pytest.MonkeyPatch, available: bool
) -> None:
    events = _stub_device(monkeypatch, available=available, execute=True)
    case = _long_sampled_pair(160)
    batch = case.batch
    prefix = batch.select_points((0, 1))
    tail = replace(
        drive_track(prefix, EnvelopeSpec("constant"), port=prefix.tracks[0].port),
        start_ns=prefix.end_ns,
        duration_ns=np.ones(2),
    )
    prefix = replace(prefix, end_ns=prefix.end_ns + 1, tracks=(*prefix.tracks, tail))
    independent = batch.select_points(tuple(range(2, 160)))
    independent = replace(
        independent,
        tracks=tuple(
            replace(track, phase_rad=track.phase_rad + 0.42)
            for track in independent.tracks
        ),
    )
    batches = (prefix, independent)
    capture = CaptureBuffer()
    with (
        closing(case.source),
        closing(Engine(1, backend="cpu")) as cpu,
        closing(Engine(1, backend="auto")) as accelerated,
    ):
        cpu_result = routing.evolve(cpu, case.source, batches, telemetry=True)
        auto_result = routing.evolve(
            accelerated, case.source, batches, telemetry=True, capture=capture
        )

    cpu_paths, auto_paths = cpu_result.paths, auto_result.paths
    assert cpu_paths.segments_by_kernel["multitone_gate"] == 160
    assert cpu_paths.routing["multitone_gate"].prepare_key_builds == 1
    if not available:
        assert auto_paths.segments_by_kernel == cpu_paths.segments_by_kernel
        assert auto_paths.routing["multitone_gate"].prepare_key_builds == 1
        np.testing.assert_array_equal(auto_result.densities, cpu_result.densities)
        assert events == ["check"]
        return
    assert auto_paths.routing["dop853"].opencl_rows == 158
    assert events == ["check", "cached", "compile"]
    prefix_record = read_capture_metadata(capture.records[0])
    assert [
        route["family"]
        for route in prefix_record["routes"]
        if route["prefix_run"] is not None
    ] == ["dop853"]
    assert auto_paths.segments_by_kernel["dop853"] == 160
    gate = auto_paths.routing.get("multitone_gate")
    assert gate is None or gate.prepare_key_builds == 0
