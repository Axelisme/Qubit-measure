"""Public routing policies for segment evolution.

Remove the constructor conflict case when Engine stops accepting families.
Keep the unknown per-call family and policy-sensitive reuse cases.
"""

from contextlib import closing
from dataclasses import replace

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
@pytest.mark.parametrize(
    ("engine_families", "families", "message"),
    [
        (None, ("not_a_family",), "unknown.*not_a_family"),
        (("t4",), ("dop853",), "families.*conflict"),
    ],
)
def test_invalid_allowlist_rejected_before_empty_acquire(
    operation, engine_families, families, message
):
    src = source()
    with (
        closing(Engine(1, families=engine_families, backend="cpu")) as engine,
        pytest.raises(ValueError, match=message),
    ):
        operation(engine, src, (), families=families)


def test_resolve_families_snapshots_allowlist_and_rejects_unknown_names():
    requested = ["t4", "t4"]
    resolved = routing.resolve_families(requested)
    requested.append("dop853")

    assert resolved == frozenset({"t4"})
    assert routing.resolve_families(None) is None
    assert routing.resolve_families([]) == frozenset()
    with pytest.raises(ValueError, match="unknown.*not_a_family"):
        routing.resolve_families(["not_a_family"])


def test_reuse_requires_the_registered_allowlist():
    src, timeline = source(), batch(1)
    key = b"same physical input"
    with closing(Engine(1, backend="cpu")) as engine:
        routing.evolve(engine, src, (timeline,), families=("t4",), reuse_key=key)

        assert not routing.reuse(engine, src, key, families=("t4", "dop853"))
        assert routing.reuse(engine, src, key, families=["t4", "t4"])


@pytest.mark.parametrize(
    ("coordinates", "family", "families", "message"),
    [
        ((0, 0, 0), "not_a_family", None, "unknown.*not_a_family"),
        ((1, 0, 0), "t4", None, "no segment.*batch_index=1"),
        ((0, 1, 0), "t4", None, "no segment.*point_id=1"),
        ((0, 0, -1), "t4", None, "no segment.*segment_index=-1"),
        ((0, 0, 1), "t4", None, "no segment.*segment_index=1"),
        ((0, 0, 0), "t4", ("dop853",), "t4.*allowlist"),
        ((0, 0, 0), "gate_cache", None, "gate_cache.*does not support"),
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
    key = b"same physical input"
    first, second = RowKey(0, 9, 0), RowKey(0, 4, 0)
    routes = {first: routing.Use("t4"), second: routing.Use("t4", check_guard=False)}
    with closing(Engine(1, backend="cpu")) as engine:
        routing.evolve(engine, src, (timeline,), routes=routes, reuse_key=key)

        assert not routing.reuse(engine, src, key)
        assert not routing.reuse(
            engine, src, key, routes={**routes, first: routing.Use("dop853")}
        )
        assert not routing.reuse(
            engine, src, key, routes={**routes, second: routing.Use("t4")}
        )
        assert routing.reuse(
            engine, src, key, routes=dict(reversed(tuple(routes.items())))
        )

        routing.evolve(engine, src, (timeline,), reuse_key=key)
        assert routing.reuse(engine, src, key, routes={})
