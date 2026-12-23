"""Route environment doubles at the public numerical boundary."""

import pytest
from zcu_tools.simulate import routing

from tests.simulators._engine import RoutingEngine


@pytest.fixture(autouse=True)
def routing_collaborators(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve real routing unless a test injects a routing-aware Engine."""
    evolve = routing.evolve

    def route(engine, source, batches, **kwargs):
        if isinstance(engine, RoutingEngine):
            return engine.route(source, batches, **kwargs)
        return evolve(engine, source, batches, **kwargs)

    # The environment owns the routing call; its Engine injection sets resources only.
    monkeypatch.setattr(routing, "evolve", route)
