"""Independent six-cavity Engines retain their own circuit physics."""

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
def backend():
    settings = parse_six_fluxonium(six_document())
    devices = DeviceManager()
    owner = SixFluxoniumSource(settings, devices)
    try:
        yield owner
    finally:
        owner.close()
        devices.close_all_devices()


@pytest.mark.sim
def test_independent_sources_and_model_keys_keep_distinct_physics_after_warmup():
    with backend() as owner:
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
