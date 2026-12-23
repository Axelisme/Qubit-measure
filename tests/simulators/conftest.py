"""Route environment doubles at the public numerical boundary."""

from weakref import ReferenceType, WeakKeyDictionary, ref

import pytest
from zcu_tools.simulate import routing
from zcu_tools.simulate.evolution import ModelSource

from tests.simulators._engine import EngineDouble, RoutingEngine


@pytest.fixture(autouse=True)
def routing_collaborators(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve real routing unless a test injects a routing-aware Engine."""
    evolve, reuse = routing.evolve, routing.reuse
    doubles = WeakKeyDictionary[ModelSource, ReferenceType[EngineDouble]]()

    def route(engine, source, batches, **kwargs):
        if isinstance(engine, EngineDouble):
            doubles[source] = ref(engine)
        else:
            doubles.pop(source, None)
        if isinstance(engine, RoutingEngine):
            return engine.route(source, batches, **kwargs)
        return evolve(engine, source, batches, **kwargs)

    def route_reuse(source, facts, **kwargs):
        # Prescribed densities come without routing records; the same test
        # collaborator answers their reuse check. Real facts use the production check.
        if (
            not facts
            and (reference := doubles.get(source)) is not None
            and (engine := reference()) is not None
        ):
            return engine.route_reuse(source, **kwargs)
        return reuse(source, facts, **kwargs)

    # The environment owns the routing call; its Engine injection sets resources only.
    monkeypatch.setattr(routing, "evolve", route)
    monkeypatch.setattr(routing, "reuse", route_reuse)
