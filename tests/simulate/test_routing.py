"""Public routing policies for segment evolution."""

from contextlib import closing
from dataclasses import replace
from weakref import ref

import numpy as np
import pytest
from zcu_tools.simulate import routing
from zcu_tools.simulate.evolution import (
    CaptureBuffer,
    Engine,
    EnvelopeSpec,
    FluxExpansion,
    FluxWaveform,
    ModelSource,
    NoValidKernel,
    read_capture_metadata,
)
from zcu_tools.simulate.routing import RowKey

from .evolution._engine import batch, source, track


@pytest.mark.parametrize("operation", [routing.evolve, routing.inspect_dispatch])
def test_invalid_allowlist_rejected_before_empty_acquire(operation):
    src = source()
    with (
        closing(Engine(1, backend="cpu")) as engine,
        pytest.raises(ValueError, match="unknown.*not_a_family"),
    ):
        operation(engine, src, (), families=("not_a_family",))


def test_resolve_families_snapshots_allowlist_and_rejects_unknown_names():
    requested = ["t4", "t4"]
    resolved = routing.resolve_families(requested)
    requested.append("dop853")

    assert resolved == frozenset({"t4"})
    assert routing.resolve_families(None) is None
    assert routing.resolve_families([]) == frozenset()
    with pytest.raises(ValueError, match="unknown.*not_a_family"):
        routing.resolve_families(["not_a_family"])


def test_returned_facts_are_reusable_after_engine_close_with_same_inputs():
    src = source()
    with closing(Engine(1, backend="cpu")) as engine:
        result = routing.evolve(engine, src, (batch(1),), families=("t4",))
        assert len(result.routing_facts) == 1

    assert not routing.reuse(source(), result.routing_facts, families=("t4",))
    assert not routing.reuse(src, result.routing_facts, families=("t4", "dop853"))
    assert not routing.reuse(src, result.routing_facts, families=("t4",), budget=1e-2)
    assert routing.reuse(src, result.routing_facts, families=["t4", "t4"])
    src.history.clear()
    assert not routing.reuse(src, result.routing_facts, families=("t4",))


def test_long_shaped_gain_sweep_returns_reusable_routing_facts():
    size = 1001
    src = source()
    envelope = EnvelopeSpec(
        "sampled",
        np.array([0.0, 1.0, 0.0], dtype=np.complex128),
        np.array([0.0, 1.5, 3.0]),
    )
    pulse = replace(track(size, envelope), amplitude=np.linspace(0.01, 0.1, size))
    timeline = replace(batch(size), tracks=(pulse,))
    with closing(Engine(1, backend="cpu")) as engine:
        result = routing.evolve(engine, src, (timeline,))

    np.testing.assert_array_equal(result.points, timeline.points)
    assert routing.reuse(src, result.routing_facts)


def test_empty_evolve_has_no_facts_and_cannot_be_reused():
    src = source()
    with closing(Engine(1, backend="cpu")) as engine:
        result = routing.evolve(engine, src, (batch(0),))

    assert result.routing_facts == ()
    with pytest.raises(ValueError, match="routing facts"):
        routing.reuse(src, result.routing_facts)


def test_saved_facts_do_not_keep_the_model_source_alive():
    src = source()
    reference = ref(src)
    with closing(Engine(1, backend="cpu")) as engine:
        facts = routing.evolve(engine, src, (batch(1),)).routing_facts
    del src

    assert reference() is None
    assert not routing.reuse(source(), facts)


@pytest.mark.parametrize(
    ("coordinates", "family", "families", "message"),
    [
        ((0, 0, 0), "not_a_family", None, "unknown.*not_a_family"),
        ((1, 0, 0), "t4", None, "no segment.*batch_index=1"),
        ((0, 1, 0), "t4", None, "no segment.*point_id=1"),
        ((0, 0, -1), "t4", None, "no segment.*segment_index=-1"),
        ((0, 0, 1), "t4", None, "no segment.*segment_index=1"),
        ((0, 0, 0), "t4", ("dop853",), "t4.*allowlist"),
    ],
)
def test_invalid_route_fails_at_entry(coordinates, family, families, message):
    with (
        closing(Engine(1, backend="cpu")) as engine,
        pytest.raises(ValueError, match=message),
    ):
        routing.evolve(
            engine,
            source(),
            (batch(1),),
            families=families,
            routes={routing.RowKey(*coordinates): routing.Use(family)},
        )


def test_route_cannot_name_a_continuation_with_no_retained_segments():
    src = source()
    timeline = replace(
        batch(1), start_ns=np.array([3.0]), initial_densities=src.initial_density[None]
    )
    with (
        closing(Engine(1, backend="cpu")) as engine,
        pytest.raises(ValueError, match="no segment.*point_id=0"),
    ):
        routing.evolve(
            engine, src, (timeline,), routes={RowKey(0, 0, 0): routing.Use("t4")}
        )


def test_explicit_route_bypasses_default_order_and_keeps_unmentioned_rows():
    src = source()
    pulse = track(2, EnvelopeSpec("constant"))
    timeline = replace(batch(2), tracks=(pulse,), points=np.array([17, 8]))
    with closing(Engine(2, backend="cpu")) as engine:
        default = routing.evolve(engine, src, (timeline,))
        routed = routing.evolve(
            engine,
            src,
            (timeline,),
            routes={RowKey(0, 8, 0): routing.Use("dop853", False)},
        )
        checked = routing.evolve(
            engine, src, (timeline,), routes={RowKey(0, 8, 0): routing.Use("dop853")}
        )

    (default_family,) = default.paths.segments_by_kernel
    assert default_family != "dop853"
    assert routed.paths.segments_by_kernel == {default_family: 1, "dop853": 1}
    np.testing.assert_array_equal(routed.densities, checked.densities)


@pytest.mark.parametrize("family", ["t4", "dop853"])
def test_skip_does_not_bypass_family_preconditions(family):
    src = source()
    timeline = replace(batch(1), tracks=(track(1, EnvelopeSpec("constant")),))
    if family == "dop853":
        waveform = FluxWaveform(
            np.array([0, 2]), np.array([0.0, 3.0]), np.array([[0.0], [0.0001]])
        )
        timeline = replace(timeline, flux_waveform=waveform)
        src = ModelSource(
            src.initial_density,
            src.model,
            FluxExpansion(np.diag([0.0, 0.1, 0.4]).astype(complex), ()),
        )
    with (
        closing(Engine(1, backend="cpu")) as engine,
        pytest.raises(NoValidKernel) as refusal,
    ):
        routing.evolve(
            engine,
            src,
            (timeline,),
            routes={RowKey(0, 0, 0): routing.Use(family, False)},
        )

    assert refusal.value.attempted == (family,)
    assert refusal.value.points == (0,)


@pytest.mark.parametrize("different", ["family", "check_guard"])
def test_prefix_is_shared_only_by_points_with_the_same_prefix_instructions(different):
    src = source()
    pulse = track(3, EnvelopeSpec("constant"), start=1.0, duration=2.0)
    timeline = replace(batch(3), tracks=(pulse,), points=np.array([9, 4, 7]))
    capture = CaptureBuffer()
    initial = routing.Use("t4", check_guard=False)
    other = routing.Use("dop853") if different == "family" else routing.Use("t4")
    with closing(Engine(2, backend="cpu")) as engine:
        result = routing.evolve(
            engine,
            src,
            (batch(0), timeline),
            routes={
                RowKey(1, 9, 0): initial,
                RowKey(1, 4, 0): initial,
                RowKey(1, 7, 0): other,
                **{RowKey(1, point, 1): routing.Use("dop853") for point in (9, 4, 7)},
            },
            capture=capture,
        )

    metadata = read_capture_metadata(capture.records[1])
    (run,) = metadata["prefix_runs"]
    assert {adopter["point"] for adopter in run["adopters"]} == {9, 4}
    first_rows = {
        event["point"]: event["family"]
        for event in metadata["routes"]
        if event["segment"] == 0 and event["family"] is not None
    }
    assert first_rows == {9: "t4", 7: other.family}
    assert result.paths.segments_by_kernel["t4"] == (2 if different == "family" else 3)


def test_reuse_requires_the_same_segment_policy_even_for_identical_physics():
    src, timeline = source(), replace(batch(2), points=np.array([9, 4]))
    first, second = RowKey(0, 9, 0), RowKey(0, 4, 0)
    routes = {first: routing.Use("t4"), second: routing.Use("t4", check_guard=False)}
    with closing(Engine(1, backend="cpu")) as engine:
        pinned = routing.evolve(engine, src, (timeline,), routes=routes)
        default = routing.evolve(engine, src, (timeline,))

    assert not routing.reuse(src, pinned.routing_facts)
    assert not routing.reuse(
        src, pinned.routing_facts, routes={**routes, first: routing.Use("dop853")}
    )
    assert not routing.reuse(
        src, pinned.routing_facts, routes={**routes, second: routing.Use("t4")}
    )
    assert routing.reuse(
        src, pinned.routing_facts, routes=dict(reversed(tuple(routes.items())))
    )
    assert routing.reuse(src, default.routing_facts, routes={})
    assert routing.reuse(src, default.routing_facts + default.routing_facts)
    assert not routing.reuse(src, default.routing_facts + pinned.routing_facts)
