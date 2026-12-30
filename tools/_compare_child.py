"""One version's side of compare_algorithms: run evolves on request in its own process.

This module, the scenes and the references come from the checkout that runs
compare_algorithms. zcu_tools comes from the version's own environment, so an older
version needs no copy of this tool. Messages are JSON lines: one ChildJob, then any
number of Open and Evolve requests, each answered by one reply.
"""

import base64
import ctypes
import io
import os
import signal
import sys
from pathlib import Path
from time import perf_counter, process_time
from typing import Literal, Self, TextIO

import numpy as np
import zcu_tools
from numpy.typing import NDArray
from pydantic import BaseModel, TypeAdapter
from zcu_tools.simulate import routing
from zcu_tools.simulate.evolution import Engine, EvolutionResult, NoValidKernel

from tools._compare_report import ACCURACY_LIMIT, RefusalStatus, Work
from tools.family_pareto_inputs import select_inputs
from tools.family_pareto_reference import ReferenceCache, load_references


class ChildJob(BaseModel):
    """First request: settings that hold for the whole process."""

    index: Path | None
    scenes: Path | None
    references: Path
    backend: Literal["auto", "cpu", "opencl"]
    workers: int
    budget: float


class Open(BaseModel):
    """Start a fresh session (source and Engine); answered by Opened."""

    scene: str
    family: str
    """An algorithm name, or default to let the simulator choose."""


class Evolve(BaseModel):
    """Run one evolve in the open session; answered by Evolved or Refused."""

    telemetry: bool
    """Collect route facts and return the density. This costs time, so only the
    untimed first evolve asks for it."""


class Hello(BaseModel):
    """Reply to ChildJob."""

    pid: int
    library: Path


class Opened(BaseModel):
    """Reply to Open."""

    identity: str
    """Digest of the scene as this version rebuilt it."""


class Refused(BaseModel):
    """The algorithm cannot run this scene within its own rules."""

    status: RefusalStatus
    reason: str


class Evolved(BaseModel):
    """One finished evolve. Only the evolve itself is timed."""

    wall_s: float
    cpu_s: float
    error: float
    """Largest absolute density difference from the reference."""
    work: dict[str, Work]
    guard_failed: dict[str, int]
    density: str | None = None
    """Base64 npy bytes, when telemetry was requested; use decoded_density."""

    @classmethod
    def with_density(
        cls,
        density: NDArray[np.complex128],
        *,
        wall_s: float,
        cpu_s: float,
        error: float,
        work: dict[str, Work],
        guard_failed: dict[str, int],
    ) -> Self:
        """Build a reply that carries the complete density."""
        buffer = io.BytesIO()
        np.save(buffer, density, allow_pickle=False)
        return cls(
            wall_s=wall_s,
            cpu_s=cpu_s,
            error=error,
            work=work,
            guard_failed=guard_failed,
            density=base64.b64encode(buffer.getvalue()).decode(),
        )

    def decoded_density(self) -> NDArray[np.complex128]:
        """Return the (points, M, M) density. Raise ValueError if none was sent."""
        if self.density is None:
            raise ValueError("this evolve did not return its density")
        return np.load(io.BytesIO(base64.b64decode(self.density)), allow_pickle=False)


_REQUEST: TypeAdapter[Open | Evolve] = TypeAdapter(Open | Evolve)


def density_error(
    actual: NDArray[np.complex128], expected: NDArray[np.complex128]
) -> float:
    """Return the largest absolute entry difference of two (..., M, M) densities.

    Raise ValueError for different or empty shapes and for nonfinite entries.
    """
    if actual.shape != expected.shape or not actual.size:
        raise ValueError("densities must have identical nonempty shapes")
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("densities must be finite")
    return float(np.max(np.abs(actual - expected)))


def check_moved(
    densities: NDArray[np.complex128],
    reference: NDArray[np.complex128],
    initial: NDArray[np.complex128],
) -> None:
    """Raise RuntimeError if a point kept the initial density but should have left it.

    Such a result means that nothing was evolved, so its time is meaningless.
    """
    for point, (got, want) in enumerate(zip(densities, reference, strict=True)):
        if (
            density_error(got, initial) <= 1e-9
            and density_error(want, initial) > ACCURACY_LIMIT
        ):
            raise RuntimeError(f"point {point} stayed at the initial density")


class _Session:
    """A scene, its reference and a fresh Engine for one algorithm."""

    def __init__(self, job: ChildJob, request: Open) -> None:
        (item,) = select_inputs(
            (request.scene,), index=job.index, scene_cache=job.scenes
        )
        (prepared,) = load_references([item], ReferenceCache(job.references))
        self.identity = prepared.physical_sha256
        self._reference = prepared.reference.density
        self._family, self._budget = request.family, job.budget
        self._scene = item.build()
        self._engine = Engine(job.workers, backend=job.backend)

    def close(self) -> None:
        try:
            self._engine.close()
        finally:
            self._scene.source.close()

    def evolve(self, *, telemetry: bool) -> Evolved | Refused:
        pinned = self._family != "default"
        families = (self._family,) if pinned else None
        source = self._scene.source
        try:
            routing.resolve_families(families)
        except ValueError as unknown:  # an older version lacks a newer algorithm
            return Refused(status="not_candidate", reason=str(unknown))
        wall, cpu = perf_counter(), process_time()
        try:
            result = routing.evolve(
                self._engine,
                source,
                (self._scene.batch,),
                families=families,
                budget=self._budget,
                telemetry=telemetry,
            )
        except NoValidKernel as refusal:
            return Refused(
                status="guard_or_precondition"
                if refusal.attempted
                else "not_candidate",
                reason=str(refusal),
            )
        cpu_s, wall_s = process_time() - cpu, perf_counter() - wall
        guard_failed = dict(result.paths.guard_failed_by_family)
        if pinned and guard_failed:
            # Evolve runs a refused algorithm when the allowlist offers no other.
            return Refused(
                status="guard_or_precondition",
                reason=f"accuracy guard failed in {guard_failed[self._family]} segments",
            )
        check_moved(result.densities, self._reference, source.initial_density)
        error = density_error(result.densities, self._reference)
        if not telemetry:
            return Evolved(
                wall_s=wall_s, cpu_s=cpu_s, error=error, work={}, guard_failed={}
            )
        return Evolved.with_density(
            result.densities,
            wall_s=wall_s,
            cpu_s=cpu_s,
            error=error,
            work=_work(result),
            guard_failed=guard_failed,
        )


def _work(result: EvolutionResult) -> dict[str, Work]:
    return {
        name: Work(
            rows=report.rows,
            prepare_cpu_s=report.prepare_cpu_s,
            apply_cpu_s=report.apply_cpu_s,
        )
        for name, report in result.paths.routing.items()
        if report.rows
    }


def serve(commands: TextIO, replies: TextIO) -> None:
    """Answer requests until commands ends, then close the open session.

    Refusals are replies. Every other error propagates and ends the process,
    because later timings of a broken process would be meaningless.
    """

    def reply(message: BaseModel) -> None:
        replies.write(message.model_dump_json() + "\n")
        replies.flush()

    job = ChildJob.model_validate_json(commands.readline())
    reply(Hello(pid=os.getpid(), library=Path(zcu_tools.__file__).resolve()))
    session: _Session | None = None
    try:
        for line in commands:
            request = _REQUEST.validate_json(line)
            if isinstance(request, Open):
                if session is not None:
                    session.close()
                session = _Session(job, request)
                reply(Opened(identity=session.identity))
            elif session is None:
                raise RuntimeError("Evolve was requested before Open")
            else:
                reply(session.evolve(telemetry=request.telemetry))
    finally:
        if session is not None:
            session.close()


def main() -> None:
    """Serve stdin and stdout, and die with the process that started this one."""
    # An evolve can run for minutes without reading stdin, so a killed controller
    # would otherwise leave it computing. 1 is PR_SET_PDEATHSIG (Linux).
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as replies:
        os.dup2(2, 1)  # library prints must not mix with replies
        serve(sys.stdin, replies)


if __name__ == "__main__":
    main()
