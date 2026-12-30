"""Compare simulator algorithms and versions on published scenes, in one table.

    python -m tools.compare_algorithms SCENE... --version now=DIR --version new=DIR
    python -m tools.compare_algorithms --show RUN.jsonl

Each version runs in its own process with the zcu_tools of its own checkout. The
tool, the scenes and the references all come from the checkout that runs it.
"""

import argparse
import os
import select
import subprocess
import sys
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, TypeAdapter

from tools._compare_child import (
    ChildJob,
    Evolve,
    Evolved,
    Hello,
    Open,
    Opened,
    Refused,
    density_error,
)
from tools._compare_report import (
    FirstEvolve,
    ProcessStarted,
    Record,
    RunEnded,
    RunStarted,
    Sample,
    Stopped,
    Version,
    read_run,
    render,
)
from tools.family_pareto_inputs import UnknownScene, select_inputs
from tools.family_pareto_reference import load_references
from tools.family_pareto_storage import local_data_directory
from tools.git_provenance import read_tested_state

ROOT = Path(__file__).resolve().parents[1]

ALL_FAMILIES: tuple[str, ...] = (
    "t4",
    "adiabatic_map",
    "flux_dop853",
    "slow_envelope",
    "dyson",
    "single_tone_rwa",
    "floquet_period",
    "t6",
    "single_tone_gate",
    "shaped_sambe",
    "period_table",
    "common_frame",
    "multitone_gate",
    "multitone_rwa",
    "floquet",
    "dop853",
)

WARMUPS = 2
SLOW_EVOLVE_S = 60
"""A first evolve above this gets no warmups and one round."""

PREPARE_TIMEOUT_S = 600
"""Limit for importing the simulator or opening a session, neither of which is timed."""

THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)


class Side(Protocol):
    """One version being measured. VersionProcess is the real one; tests script it."""

    @property
    def version(self) -> Version: ...

    def open(self, scene: str, family: str) -> str:
        """Start a fresh session and return the scene digest that it computed.

        Raise TimeoutError if the version is not ready within PREPARE_TIMEOUT_S.
        """
        ...

    def evolve(self, *, telemetry: bool) -> Evolved | Refused:
        """Run one evolve in that session, or raise TimeoutError above its limit."""
        ...


class VersionProcess:
    """A version's child process, started when first needed and after each timeout."""

    def __init__(
        self,
        version: Version,
        job: ChildJob,
        *,
        timeout_s: float,
        record: Callable[[Record], None],
    ) -> None:
        self.version = version
        self._job, self._timeout_s, self._record = job, timeout_s, record
        self._process: subprocess.Popen[str] | None = None

    def open(self, scene: str, family: str) -> str:
        if self._process is None:
            self._start()
        request = Open(scene=scene, family=family)
        return Opened.model_validate_json(
            self._ask(request, PREPARE_TIMEOUT_S)
        ).identity

    def evolve(self, *, telemetry: bool) -> Evolved | Refused:
        reply = self._ask(Evolve(telemetry=telemetry), self._timeout_s)
        return _REPLY.validate_json(reply)

    def close(self) -> None:
        """Kill the process, if any, and wait for it. A later open starts another."""
        if self._process is not None:
            self._process.kill()
            self._process.communicate()
            self._process = None

    def _start(self) -> None:
        checkout = self.version.checkout
        # Not `uv run`: that would put uv between us and the process we must kill.
        # The process stays in our group, so run_heavy can also stop it.
        self._process = subprocess.Popen(
            [checkout / ".venv/bin/python", "-P", "-m", "tools._compare_child"],
            cwd=checkout,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        hello = Hello.model_validate_json(self._ask(self._job, PREPARE_TIMEOUT_S))
        if not hello.library.is_relative_to(checkout):
            raise RuntimeError(
                f"{self.version.name} imported {hello.library}, not its own checkout"
            )
        self._record(
            ProcessStarted(
                version=self.version.name, pid=hello.pid, library=hello.library
            )
        )

    def _ask(self, request: BaseModel, timeout_s: float) -> str:
        process = self._process
        if process is None or process.stdin is None or process.stdout is None:
            raise RuntimeError(f"{self.version.name} has no running process")
        process.stdin.write(request.model_dump_json() + "\n")
        process.stdin.flush()
        # Every request has exactly one reply line, so no reply waits in the buffer.
        if not select.select([process.stdout], [], [], timeout_s)[0]:
            self.close()
            raise TimeoutError(
                f"{self.version.name} gave no reply within {timeout_s:g} s"
            )
        reply = process.stdout.readline()
        if not reply:
            raise RuntimeError(
                f"{self.version.name} stopped with exit {process.wait()}; see its error above"
            )
        return reply


_REPLY: TypeAdapter[Evolved | Refused] = TypeAdapter(Evolved | Refused)


def measure_family(
    sides: Sequence[Side],
    scene: str,
    family: str,
    *,
    identity: str,
    rounds: int,
    record: Callable[[Record], None],
) -> None:
    """Measure one algorithm on one scene for every version, recording each event.

    Every version first runs an evolve with telemetry, which is not a timing
    sample. It runs again on a fresh Engine, and the second one is recorded,
    because the first includes Numba compilation in a checkout without a cache.
    Versions that finish get WARMUPS untimed evolves and then the
    rounds. A round samples one version once; with several versions it samples
    them in order and again in reverse, which cancels linear drift. If a first
    evolve took longer than SLOW_EVOLVE_S, it is not repeated, there are no
    warmups and there is one round.
    A refusal or an evolve above the limit drops only that version. A session
    that does not open in time says nothing about the algorithm, so its
    TimeoutError propagates. identity is the expected scene digest; a version
    that reads another scene raises ValueError before any evolve. A refusal
    after the first evolve raises RuntimeError.
    """
    for side in sides:
        found = side.open(scene, family)
        if found != identity:
            raise ValueError(
                f"{side.version.name} reads a different scene as {scene}: "
                f"{found}, expected {identity}"
            )
    active: list[Side] = []
    baseline: Evolved | None = None
    slow = False
    for side in sides:
        first = _first_evolve(side, scene, family, record)
        if first is None:
            continue
        difference = None
        if side is sides[0]:
            baseline = first
        elif baseline is not None:
            difference = density_error(
                first.decoded_density(), baseline.decoded_density()
            )
        record(
            FirstEvolve(
                scene=scene,
                version=side.version.name,
                family=family,
                difference=difference,
                **first.model_dump(exclude={"density"}),
            )
        )
        slow |= first.wall_s > SLOW_EVOLVE_S
        active.append(side)

    for _ in range(0 if slow else WARMUPS):
        active = [side for side in active if _evolve(side, scene, family, record)]
    for number in range(1 if slow else rounds):
        for side in [*active, *reversed(active)] if len(sides) > 1 else [*active]:
            if side not in active:
                continue  # it timed out earlier in this round
            timed = _evolve(side, scene, family, record)
            if timed is None:
                active.remove(side)
                continue
            record(
                Sample(
                    scene=scene,
                    version=side.version.name,
                    family=family,
                    round=number,
                    wall_s=timed.wall_s,
                    cpu_s=timed.cpu_s,
                    error=timed.error,
                )
            )


def _first_evolve(
    side: Side, scene: str, family: str, record: Callable[[Record], None]
) -> Evolved | None:
    """Return one evolve with telemetry, without compilation unless it is slow.

    A stopped version is recorded and gives None.
    """
    first = _evolve(side, scene, family, record, first=True)
    if first is None or first.wall_s > SLOW_EVOLVE_S:
        return first
    side.open(scene, family)
    return _evolve(side, scene, family, record, first=True)


def _evolve(
    side: Side,
    scene: str,
    family: str,
    record: Callable[[Record], None],
    *,
    first: bool = False,
) -> Evolved | None:
    """Run one evolve. On a timeout or first refusal, record it and return None."""
    try:
        reply = side.evolve(telemetry=first)
    except TimeoutError as late:
        status, reason = "timeout", str(late)
    else:
        if isinstance(reply, Evolved):
            return reply
        status, reason = reply.status, reply.reason
        if not first:
            raise RuntimeError(
                f"{side.version.name} {family} was refused after it had run: {reason}"
            )
    record(
        Stopped(
            scene=scene,
            version=side.version.name,
            family=family,
            status=status,
            reason=reason,
        )
    )
    return None


def _positive_int(text: str) -> int:
    if (value := int(text)) < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def _positive_float(text: str) -> float:
    if not isfinite(value := float(text)) or value <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return value


def _version(text: str) -> Version:
    name, separator, location = text.partition("=")
    checkout, _, backend = location.partition("@")
    if not (name and separator and checkout):
        raise argparse.ArgumentTypeError("expected NAME=DIR or NAME=DIR@BACKEND")
    if backend not in ("", "auto", "cpu", "opencl"):
        raise argparse.ArgumentTypeError(f"unknown backend: {backend}")
    path = Path(checkout).resolve()
    if not (path / ".venv/bin/python").exists():
        raise argparse.ArgumentTypeError(
            f"{path} has no environment; run: uv sync --directory {path} --locked"
        )
    state = read_tested_state(path)
    return Version(
        name=name,
        checkout=path,
        commit=state.head,
        dirty=state.dirty,
        backend=backend or "auto",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = parser.add_argument
    add("scene", nargs="*", help="published scenes (default: the default selection)")
    add(
        "--version",
        action="append",
        type=_version,
        metavar="NAME=DIR[@BACKEND]",
        help="checkout to measure, repeatable; the first is the baseline "
        "(default: this checkout). BACKEND is auto, cpu or opencl",
    )
    add(
        "--family",
        action="append",
        choices=[*ALL_FAMILIES, "default"],
        metavar="NAME",
        help="algorithm, repeatable; default lets the simulator choose "
        f"(default: all of {', '.join(ALL_FAMILIES)})",
    )
    add("--references", type=Path, help="reference directory (default: shared cache)")
    add("--index", type=Path, help="scene list to use instead of the tracked ones")
    add("--scenes", type=Path, help="numeric scene files belonging to --index")
    add("--rounds", type=_positive_int, default=5)
    add("--timeout", type=_positive_float, default=300, help="seconds per evolve")
    add("--workers", type=_positive_int, default=1)
    add("--budget", type=_positive_float, default=1e-3, help="evolve error allowance")
    add("--out", type=Path, help="new event file (default: shared benchmark directory)")
    add("--check", action="store_true", help="only check scenes and references")
    add("--show", type=Path, metavar="FILE", help="print the tables of an event file")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command; None reads the process arguments.

    Return 0 on success, including runs with refusals and timeouts, and 1 when a
    scene file or reference is missing. argparse exits with 2 for invalid usage.
    Failures of a version's process or of the simulator propagate; the event file
    keeps what was measured.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    if args.show is not None:
        print(render(read_run(args.show)))
        return 0
    versions = args.version or [_version(f"here={ROOT}")]
    if len({version.name for version in versions}) < len(versions):
        parser.error("--version names must be different")
    if args.out is not None and args.out.exists():
        parser.error(f"--out already exists: {args.out}")
    index = args.index and args.index.resolve()
    scenes = args.scenes and args.scenes.resolve()
    references = (args.references or local_data_directory() / "references").resolve()
    try:
        inputs = select_inputs(args.scene, index=index, scene_cache=scenes)
        prepared = load_references(inputs, references)
    except UnknownScene as unknown:
        parser.error(str(unknown))
    except FileNotFoundError as missing:
        print(missing, file=sys.stderr)
        return 1
    if args.check:
        print("\n".join(f"{item.name} ready" for item in prepared))
        return 0

    started = datetime.now(timezone.utc)
    out = args.out or (
        local_data_directory() / "runs" / f"{started:%Y%m%dT%H%M%S%fZ}.jsonl"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    families = args.family or list(ALL_FAMILIES)
    # Line buffering hands every finished event to the system, so a kill keeps it.
    with out.open("x", encoding="utf-8", buffering=1) as file:
        print(f"events: {out}", file=sys.stderr)

        def record(event: Record) -> None:
            file.write(event.model_dump_json() + "\n")

        record(
            RunStarted(
                started_at=started.isoformat(),
                versions=versions,
                scenes=[item.name for item in prepared],
                families=families,
                rounds=args.rounds,
                timeout_s=args.timeout,
                workers=args.workers,
                budget=args.budget,
                thread_settings={k: os.environ.get(k) for k in THREAD_VARIABLES},
                argv=sys.argv[1:] if argv is None else argv,
            )
        )
        sides = [
            VersionProcess(
                version,
                ChildJob(
                    index=index,
                    scenes=scenes,
                    references=references,
                    backend=version.backend,
                    workers=args.workers,
                    budget=args.budget,
                ),
                timeout_s=args.timeout,
                record=record,
            )
            for version in versions
        ]
        try:
            for item in prepared:
                for family in families:
                    print(f"{item.name} {family}", file=sys.stderr)
                    measure_family(
                        sides,
                        item.name,
                        family,
                        identity=item.physical_sha256,
                        rounds=args.rounds,
                        record=record,
                    )
        finally:
            for side in sides:
                side.close()
        record(RunEnded())
    print(render(read_run(out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
