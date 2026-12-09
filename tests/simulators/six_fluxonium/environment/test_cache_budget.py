"""Routing-facts allowances and independent source physics through Engine."""

from contextlib import contextmanager
from dataclasses import replace
from threading import Event

import pytest
from zcu_tools.device import DeviceManager
from zcu_tools.simulate import routing
from zcu_tools.simulate.evolution import Engine, ModelSource
from zcu_tools.simulators.six_fluxonium.config import parse_six_fluxonium
from zcu_tools.simulators.six_fluxonium.environment.runtime import SixFluxoniumSource

from tests.simulate.evolution._engine import batch, source
from tests.simulators.six_fluxonium.config._data import six_document


@contextmanager
def backend(**limits: int):
    document = six_document()
    document["numerics"].update(limits)
    try:
        settings = parse_six_fluxonium(document)
    except ValueError as error:
        pytest.fail(
            f"six-source numerics must accept environment cache budgets: {error}"
        )
    devices = DeviceManager()
    owner = SixFluxoniumSource(settings, devices)
    try:
        yield owner
    finally:
        owner.close()
        devices.close_all_devices()


@pytest.mark.parametrize(("total", "retained"), [(6000, False), (600_000, True)])
def test_routing_budget_is_divided_and_never_authorizes_another_source(total, retained):
    key = b"complete-caller-content" * 100
    with backend(routing_cache_bytes=total) as owner:
        for single in owner.sources:
            src = source()
            routing.evolve(
                single.engine, src, (batch(1),), cancel=Event(), reuse_key=key
            )
            assert routing.reuse(single.engine, src, key) is retained
            assert routing.reuse(single.engine, source(), key) is False


def test_independent_sources_and_model_keys_keep_distinct_physics_after_warmup():
    with backend(
        routing_cache_bytes=600_000,
    ) as owner:
        expected = []
        sources = []
        for index in range(6):
            base = source()
            model = replace(
                base.model((0,)),
                identity=f"circuit-{index}",
                rates_per_ns=base.model((0,)).rates_per_ns * (index + 1),
            )
            src = ModelSource(
                base.initial_density, lambda level, m=model: replace(m, level=level)
            )
            sources.append(src)
            reference = Engine(1)
            try:
                result = routing.evolve(reference, src, (batch(1),), cancel=Event())
                expected.append(result.densities.tobytes())
            finally:
                reference.close()
        assert len(set(expected)) == 6
        for _ in range(2):
            for single, src, truth in zip(
                owner.sources, sources, expected, strict=True
            ):
                # All engines see identical row keys, but circuit identities differ.
                actual = routing.evolve(single.engine, src, (batch(1),), cancel=Event())
                assert actual.densities.tobytes() == truth
        # A different source must use its own circuit's rates.
        actual = routing.evolve(
            owner.sources[0].engine, sources[-1], (batch(1),), cancel=Event()
        )
        assert actual.densities.tobytes() == expected[-1]
