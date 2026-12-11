"""Bind non-evolving Engines while keeping builder-owned environment lifetimes."""

import weakref
from contextlib import ExitStack, contextmanager
from types import ModuleType

import pytest
from zcu_tools.simulate.evolution import Engine
from zcu_tools.simulators.environment import SimulationEnvironment
from zcu_tools.simulators.ftf.config import FTFSettings
from zcu_tools.simulators.ftf.environment import runtime as ftf_runtime
from zcu_tools.simulators.single_fluxonium.config import SingleFluxoniumSettings
from zcu_tools.simulators.single_fluxonium.environment import runtime as single_runtime
from zcu_tools.simulators.telemetry import TelemetrySettings

from tests.simulators._engine import EngineDouble


@pytest.fixture
def six_engines(monkeypatch: pytest.MonkeyPatch):
    """Keep six real independent sources, replacing only their numeric Engines."""
    from zcu_tools.simulators.six_fluxonium.environment import runtime

    created: list[EngineDouble] = []

    def engine_factory(*args, **kwargs):
        engine = EngineDouble(*args, **kwargs)
        created.append(engine)
        return engine

    # SixFluxoniumSource has no public Engine injection point.
    monkeypatch.setattr(runtime, "Engine", engine_factory)
    return created


def record_engines(
    monkeypatch: pytest.MonkeyPatch, runtime: ModuleType
) -> list[weakref.ReferenceType[Engine]]:
    """Let runtime's builder create real Engines and keep only weak references."""
    created: list[weakref.ReferenceType[Engine]] = []

    def engine_factory(*args, **kwargs):
        engine = Engine(*args, **kwargs)
        created.append(weakref.ref(engine))
        return engine

    # Builders own their Engines and expose no injection point; only observe them.
    monkeypatch.setattr(runtime, "Engine", engine_factory)
    return created


def own_environment(
    stack: ExitStack, env: SimulationEnvironment
) -> SimulationEnvironment:
    """Close the environment, backend and drivers, when the stack exits."""
    stack.callback(env.close)
    return env


@contextmanager
def _use_engine(runtime: ModuleType, engine: EngineDouble | None):
    # Sources accept an Engine, but the builder owns its source and exposes no
    # Engine argument. Replace only the numeric collaborator during construction.
    def create(*args, **kwargs):
        return EngineDouble(*args, **kwargs) if engine is None else engine

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(runtime, "Engine", create)
        yield


def single_environment(
    configuration: SingleFluxoniumSettings, *, soccfg, engine=None, **kwargs
):
    """Use the real builder with a non-evolving Engine and no diagnostic writes."""
    numerics = configuration.numerics.model_copy(
        update={"telemetry": TelemetrySettings(enabled=False)}
    )
    with _use_engine(single_runtime, engine):
        return single_runtime.single_fluxonium(
            configuration.model_copy(update={"numerics": numerics}),
            soccfg=soccfg,
            **kwargs,
        )


def ftf_environment(configuration: FTFSettings, *, soccfg, engine=None, **kwargs):
    """Keep the real builder and bind its source to a non-evolving Engine."""
    with _use_engine(ftf_runtime, engine):
        return ftf_runtime.ftf(configuration, soccfg=soccfg, **kwargs)
