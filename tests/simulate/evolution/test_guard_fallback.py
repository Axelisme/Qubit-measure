"""Execution decisions at the public routing boundary."""

import warnings
from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.simulate import evolution, routing
from zcu_tools.simulate.evolution import (
    Engine,
    EnvelopeSpec,
    FluxWaveform,
    NoValidKernel,
)
from zcu_tools.simulate.routing import RowKey, Use

from . import _common_frame
from ._engine import RecordingKernel, batch, source, track
from .contract.floquet_cases import floquet_case

pytestmark = pytest.mark.sim


def plateau():
    tone = replace(track(1, EnvelopeSpec("constant")), amplitude=np.array([0.006]))
    return replace(batch(1), tracks=(tone,))


@pytest.mark.parametrize("telemetry", [False, True])
def test_pinned_dyson_accuracy_refusal_completes_and_warns_once(telemetry):
    model = source()
    with (
        closing(Engine(1, backend="cpu")) as engine,
        pytest.warns(RuntimeWarning, match=r"guard.*dyson: 1") as observed,
    ):
        checked = routing.evolve(
            engine,
            model,
            (plateau(),),
            families=("dyson",),
            telemetry=telemetry,
            reuse_key=b"checked-dyson",
        )
        assert routing.reuse(engine, model, b"checked-dyson", families=("dyson",))
    assert len(observed) == 1
    assert checked.paths.segments_by_kernel == {"dyson": 1}
    assert checked.paths.guard_failed_by_family == {"dyson": 1}
    assert checked.paths.guard_unchecked_by_family == {}

    with (
        closing(Engine(1, backend="cpu")) as engine,
        warnings.catch_warnings(record=True) as observed,
    ):
        warnings.simplefilter("always")
        routes = {RowKey(0, 0, 0): Use("dyson", check_guard=False)}
        unchecked = routing.evolve(
            engine, model, (plateau(),), routes=routes, reuse_key=b"dyson"
        )
        assert routing.reuse(engine, model, b"dyson", routes=routes)
    assert not observed
    assert unchecked.paths.guard_failed_by_family == {}
    assert unchecked.paths.guard_unchecked_by_family == {"dyson": 1}
    np.testing.assert_array_equal(unchecked.densities, checked.densities)


def test_published_capture_keeps_evolve_guard_counts_without_telemetry(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("ZCU_TOOLS_CACHE_DIR", str(tmp_path))
    capture = evolution.CaptureBuffer()
    first = plateau()
    second = replace(first, points=np.array([1]))
    routes = {
        RowKey(0, 0, 0): Use("dyson"),
        RowKey(1, 1, 0): Use("dyson", check_guard=False),
    }
    with (
        closing(source()) as model,
        closing(Engine(1, backend="cpu")) as engine,
        pytest.warns(RuntimeWarning, match=r"guard.*dyson: 1"),
    ):
        routing.evolve(engine, model, (first, second), routes=routes, capture=capture)
    path = evolution.write_capture(capture)
    assert path is not None
    records = evolution.read_frozen_manifest(path)
    assert len(records) == 2
    for record, decision in zip(records, ("rejected", "unchecked"), strict=True):
        metadata = evolution.read_capture_metadata(record)
        assert [
            candidate
            for route in metadata["routes"]
            for candidate in route["candidates"]
        ] == [{"family": "dyson", "guard": decision}]
        assert metadata["guard_failed_by_family"] == {"dyson": 1}
        assert metadata["guard_unchecked_by_family"] == {"dyson": 1}
        assert metadata["capture_metadata_version"] == "routing-guards-v1"


def single_tone_case(family):
    duration, gain, frequency, budget = 3.0, 0.006, 0.1, 3e-4
    envelope = EnvelopeSpec("constant")
    if family == "floquet_period":
        gain, frequency, budget = 0.8, 0.031, 1e-3
    elif family in ("period_table", "single_tone_gate"):
        envelope = EnvelopeSpec("sampled", np.array([0.8, 0.9, 1.0]), np.arange(3.0))
        if family == "period_table":
            gain = 0.08
    tone = replace(
        track(1, envelope, duration=duration),
        amplitude=np.array([gain]),
        frequency_ghz=np.array([frequency]),
    )
    return replace(batch(1, duration=duration), tracks=(tone,)), budget


@pytest.mark.parametrize(
    "family",
    ["dyson", "period_table", "floquet_period", "single_tone_rwa", "single_tone_gate"],
)
def test_single_tone_frontend_does_not_skip_preconditions(family):
    routes = {RowKey(0, 0, 0): Use(family, check_guard=False)}
    with (
        closing(Engine(1, backend="cpu")) as engine,
        pytest.raises(NoValidKernel, match=r"requires .*tone"),
    ):
        routing.evolve(engine, source(), (batch(1),), routes=routes)


@pytest.mark.parametrize(
    "family", ["period_table", "floquet_period", "single_tone_rwa", "single_tone_gate"]
)
def test_single_tone_accuracy_rejection_remains_executable(family):
    timeline, budget = single_tone_case(family)
    with closing(Engine(1, backend="cpu")) as engine:
        with pytest.warns(RuntimeWarning, match=rf"guard.*{family}: 1"):
            checked = routing.evolve(
                engine, source(), (timeline,), budget=budget, families=(family,)
            )
        with warnings.catch_warnings(record=True) as observed:
            warnings.simplefilter("always")
            unchecked = routing.evolve(
                engine,
                source(),
                (timeline,),
                budget=budget,
                routes={RowKey(0, 0, 0): Use(family, check_guard=False)},
            )
    assert not observed
    assert checked.paths.guard_failed_by_family == {family: 1}
    assert unchecked.paths.guard_unchecked_by_family == {family: 1}
    np.testing.assert_array_equal(unchecked.densities, checked.densities)


@pytest.mark.parametrize("family", ["floquet", "common_frame", "shaped_sambe"])
def test_prepared_accuracy_rejection_remains_executable(family):
    budget = 1e-3
    if family == "floquet":
        case = floquet_case("bound-refusal")
        model, timeline = case.source, case.batch
    elif family == "common_frame":
        model = _common_frame.model_source(coherent=True)
        timeline = _common_frame.batch([32], gain=0.3)
        envelope = EnvelopeSpec(
            "sampled",
            np.array([0.5 + 0.5j, 0.5 - 0.5j] * 81),
            np.arange(162, dtype=np.float64) * 0.5,
        )
        timeline = replace(
            timeline,
            tracks=tuple(
                replace(tone, envelopes=(envelope,)) for tone in timeline.tracks
            ),
        )
    else:
        model = source()
        timeline, _ = single_tone_case("single_tone_gate")
        (tone,) = timeline.tracks
        rapid = EnvelopeSpec("sampled", np.array([0.8, 1.0]), np.array([0.0, 0.01]))
        timeline = replace(
            timeline,
            tracks=(replace(tone, amplitude=np.array([0.00005]), envelopes=(rapid,)),),
        )
    with closing(model), closing(Engine(1, backend="cpu")) as engine:
        with pytest.warns(RuntimeWarning, match=rf"guard.*{family}: 1"):
            checked = routing.evolve(
                engine, model, (timeline,), budget=budget, families=(family,)
            )
        key = RowKey(0, int(timeline.points[0]), 0)
        with warnings.catch_warnings(record=True) as observed:
            warnings.simplefilter("always")
            unchecked = routing.evolve(
                engine,
                model,
                (timeline,),
                budget=budget,
                routes={key: Use(family, check_guard=False)},
            )
    assert not observed
    assert checked.paths.guard_failed_by_family == {family: 1}
    assert unchecked.paths.guard_unchecked_by_family == {family: 1}
    np.testing.assert_array_equal(checked.densities, unchecked.densities)


def test_floquet_sample_extent_remains_a_precondition():
    case = floquet_case("bound-refusal")
    stark, probe = case.batch.tracks
    timeline = replace(
        case.batch, tracks=(replace(stark, amplitude=np.array([1000.0])), probe)
    )
    with (
        closing(case.source),
        closing(Engine(1, backend="cpu")) as engine,
        pytest.raises(NoValidKernel, match="sampling"),
    ):
        routing.evolve(
            engine,
            case.source,
            (timeline,),
            routes={
                RowKey(0, int(timeline.points[0]), 0): Use("floquet", check_guard=False)
            },
        )


def test_common_frame_denominator_remains_a_precondition():
    model = _common_frame.model_source()
    timeline = _common_frame.batch([32], gain=0.3)
    pump, stokes = timeline.tracks
    energies = model.model((0,)).energies_ghz
    gap = energies[2] - energies[1]
    timeline = replace(
        timeline,
        tracks=(
            replace(pump, frequency_ghz=np.array([gap])),
            replace(stokes, frequency_ghz=np.array([0.2 - gap])),
        ),
    )
    with (
        closing(model),
        closing(Engine(1, backend="cpu")) as engine,
        pytest.raises(NoValidKernel, match="denominator"),
    ):
        routing.evolve(
            engine,
            model,
            (timeline,),
            routes={
                RowKey(0, int(timeline.points[0]), 0): Use(
                    "common_frame", check_guard=False
                )
            },
        )


def test_shaped_sambe_zero_carrier_remains_a_precondition():
    timeline, budget = single_tone_case("single_tone_gate")
    (tone,) = timeline.tracks
    timeline = replace(timeline, tracks=(replace(tone, frequency_ghz=np.array([0.0])),))
    with (
        closing(Engine(1, backend="cpu")) as engine,
        pytest.raises(NoValidKernel, match="nonzero.*carrier|carrier.*0.03"),
    ):
        routing.evolve(
            engine,
            source(),
            (timeline,),
            budget=budget,
            routes={RowKey(0, 0, 0): Use("shaped_sambe", check_guard=False)},
        )


def test_earliest_accuracy_refusal_survives_worker_selection():
    case = floquet_case("bound-refusal")
    with (
        closing(case.source),
        closing(Engine(2, backend="cpu")) as engine,
        pytest.warns(RuntimeWarning, match="guard.*multitone_rwa: 1"),
    ):
        result = routing.evolve(
            engine,
            case.source,
            (case.batch,),
            families=("multitone_rwa", "floquet"),
            budget=3e-4,
        )
    assert result.paths.segments_by_kernel == {"multitone_rwa": 1}
    assert result.paths.guard_failed_by_family == {"multitone_rwa": 1}


def test_later_acceptance_beats_an_earlier_accuracy_refusal():
    with (
        closing(Engine(1, backend="cpu")) as engine,
        warnings.catch_warnings(record=True) as observed,
    ):
        warnings.simplefilter("always")
        result = routing.evolve(
            engine, source(), (plateau(),), families=("dyson", "t6"), telemetry=True
        )
    assert not observed
    assert result.paths.segments_by_kernel == {"t6": 1}
    assert not result.paths.guard_failed_by_family
    assert result.paths.routing["dyson"].rejected_rows == 1


def test_one_warning_counts_prefix_adopters_not_physical_runs():
    head = replace(track(3, EnvelopeSpec("constant")), amplitude=np.full(3, 0.006))
    tail = track(3, EnvelopeSpec("constant"), start=3)
    timeline = replace(batch(3, duration=6), tracks=(head, tail))
    routes = {
        RowKey(0, point, 0): Use("dyson", check_guard=point != 2) for point in range(3)
    }
    with (
        closing(Engine(2, backend="cpu")) as engine,
        pytest.warns(RuntimeWarning, match="guard.*dyson: 2") as observed,
    ):
        result = routing.evolve(
            engine, source(), (timeline,), families=("dyson", "t6"), routes=routes
        )
    assert len(observed) == 1
    assert result.paths.guard_failed_by_family == {"dyson": 2}
    assert result.paths.guard_unchecked_by_family == {"dyson": 1}


@pytest.mark.parametrize("stage", ["prepare", "apply"])
def test_numerical_failure_propagates_without_trying_another_family(stage):
    failure = RuntimeError(f"synthetic {stage} numerical failure")

    class Failing(RecordingKernel):
        def prepare(self, keys, table, rows, context):
            if stage == "prepare":
                raise failure
            return super().prepare(keys, table, rows, context)

        def apply(self, prepared, key_index, table, rows, states, context):
            raise failure

    later = RecordingKernel("t6")
    with (
        closing(Engine(1, backend="cpu", kernels=(Failing("dyson"), later))) as engine,
        pytest.raises(RuntimeError, match=str(failure)) as reported,
    ):
        routing.evolve(engine, source(), (plateau(),), families=("dyson", "t6"))
    assert reported.value is failure or reported.value.__cause__ is failure
    assert later.calls == []


def test_t4_pin_reports_flux_drive_as_the_precondition_failure():
    waveform = FluxWaveform(
        np.array([0, 2]), np.array([0.0, 3.0]), np.array([[0.0], [0.1]])
    )
    timeline = replace(batch(1), flux_waveform=waveform)
    with (
        closing(source()) as model,
        closing(Engine(1, backend="cpu")) as engine,
        pytest.raises(NoValidKernel, match="t4:.*flux drive"),
    ):
        routing.evolve(
            engine,
            model,
            (timeline,),
            routes={RowKey(0, 0, 0): Use("t4", check_guard=False)},
        )


def test_multitone_rwa_rejects_constant_same_port_even_when_unchecked():
    timeline = plateau()
    (tone,) = timeline.tracks
    timeline = replace(
        timeline, tracks=(tone, replace(tone, frequency_ghz=np.array([0.13])))
    )
    with (
        closing(Engine(1, backend="cpu")) as engine,
        pytest.raises(NoValidKernel, match="distinct ports"),
    ):
        routing.evolve(
            engine,
            source(),
            (timeline,),
            routes={RowKey(0, 0, 0): Use("multitone_rwa", check_guard=False)},
        )
