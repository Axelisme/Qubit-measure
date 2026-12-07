"""Public routing policies for segment evolution.

Remove the constructor conflict case when Engine stops accepting families.
Keep the unknown per-call family and policy-sensitive reuse cases.
"""

from contextlib import closing

import pytest
from zcu_tools.simulate import routing
from zcu_tools.simulate.evolution import Engine

from .evolution._engine import batch, source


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
