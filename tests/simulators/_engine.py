"""Non-evolving collaborator for environment composition tests."""

from collections.abc import Collection, Sequence
from contextlib import nullcontext
from typing import override

import numpy as np
from numpy.typing import NDArray
from zcu_tools.simulate import routing
from zcu_tools.simulate.boundary import CancellationQuery
from zcu_tools.simulate.evolution import (
    Cancelled,
    CaptureBuffer,
    Engine,
    EvolutionResult,
    ModelSource,
    PathDiagnostics,
    SampledRWAProbeMemo,
    TimelineBatch,
)


def controlled_engine(engine: Engine) -> "EngineDouble":
    """Return the injected collaborator or report a test setup error."""
    if not isinstance(engine, EngineDouble):
        raise AssertionError("environment must use its injected EngineDouble")
    return engine


_evolve = routing.evolve


class RoutingEngine(Engine):
    """Execution resources with an overridable routing call for environment tests."""

    def route(
        self,
        source: ModelSource,
        batches: Sequence[TimelineBatch],
        *,
        families: Collection[str] | None = None,
        budget: float = 1e-3,
        cancel: CancellationQuery | None = None,
        telemetry: bool = False,
        reuse_key: bytes | None = None,
        capture: CaptureBuffer | None = None,
        probe_memo: SampledRWAProbeMemo | None = None,
    ) -> EvolutionResult:
        """Delegate the intercepted call to the real routing function."""
        return _evolve(
            self,
            source,
            batches,
            families=families,
            budget=budget,
            cancel=cancel,
            telemetry=telemetry,
            reuse_key=reuse_key,
            capture=capture,
            probe_memo=probe_memo,
        )


class EngineDouble(RoutingEngine):
    """Return supplied densities, or the input density unchanged, without solving.

    The unchanged-input fixture represents a prescribed identity result, not a
    numerical reference. Tests needing distinct point populations supply result.
    reuse_allowed is an explicit collaborator answer controlled by the test.
    error lets environment tests observe propagation of an Engine failure.
    requested_families records the latest call's allowlist without routing it.
    """

    def __init__(
        self,
        workers: int = 1,
        *,
        result: EvolutionResult | None = None,
        **kwargs,
    ) -> None:
        super().__init__(workers, **kwargs)
        self.requested_families: Collection[str] | None = None
        self.result = result
        self.calls: list[tuple[ModelSource, tuple[TimelineBatch, ...]]] = []
        self.reuse_allowed = True
        self.error: Exception | None = None
        self.captures: list[CaptureBuffer | None] = []

    @override
    def route(
        self,
        source: ModelSource,
        batches: Sequence[TimelineBatch],
        *,
        families: Collection[str] | None = None,
        budget: float = 1e-3,
        cancel: CancellationQuery | None = None,
        telemetry: bool = False,
        reuse_key: bytes | None = None,
        capture: CaptureBuffer | None = None,
        probe_memo: SampledRWAProbeMemo | None = None,
    ) -> EvolutionResult:
        """Record the public handoff and deliver the fixture's Engine answer."""
        self.calls.append((source, tuple(batches)))
        self.requested_families = families
        self.captures.append(capture)
        scope = (
            nullcontext()
            if capture is None
            else capture.recording(source, batches, budget, families)
        )
        with scope:
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            if self.error is not None:
                raise self.error
            if self.result is not None:
                return self.result
            points = np.concatenate([batch.points for batch in batches])
            densities: NDArray[np.complex128] = np.concatenate(
                [
                    np.repeat(source.initial_density[None], len(batch.points), axis=0)
                    if batch.initial_densities is None
                    else batch.initial_densities
                    for batch in batches
                ]
            )
            return EvolutionResult(points, densities, PathDiagnostics())

    def route_reuse(
        self,
        source: ModelSource,
        key: bytes,
        *,
        families: Collection[str] | None = None,
        cancel: CancellationQuery | None = None,
        budget: float = 1e-3,
    ) -> bool:
        """Return the test-controlled reuse answer, including cancellation."""
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        if self.error is not None:
            raise self.error
        return self.reuse_allowed
