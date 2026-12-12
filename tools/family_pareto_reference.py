"""Cache-only reference preflight for a complete measurement selection."""

from contextlib import closing
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from shlex import join
from time import perf_counter, process_time

from zcu_tools.simulate.evolution import (
    ReferenceResult,
    digest,
    load_reference,
    reference_key,
)

from tools.family_pareto_inputs import Input, physical_input


@dataclass(frozen=True)
class ReferenceCache:
    """Select an existing reference directory; None is a missing configuration.

    Loading is always cache-only. No caller can enable solving or cache writes.
    """

    directory: Path | None


@dataclass(frozen=True)
class PreparedReference:
    """One input's ready reference and untimed loading facts.

    name identifies the input. physical_sha256 includes model identity;
    oracle_sha256 omits it. key is the simulator-owned reference cache key.
    reference is shared by object identity for equal keys in the selection.
    wall_seconds/cpu_seconds cover cache loading, not scene reconstruction.
    Reused references report zero additional load time.
    """

    name: str
    physical_sha256: str
    oracle_sha256: str
    key: str
    reference: ReferenceResult
    wall_seconds: float
    cpu_seconds: float


def _producer_command(item: Input, directory: Path) -> str | None:
    location = item.location
    if location is None:
        return None
    return join(
        [
            "uv",
            "run",
            "--directory",
            str(Path(__file__).resolve().parents[1]),
            "--no-sync",
            "--",
            "python",
            "-m",
            "tests.simulate.evolution.contract.family_pareto_reference_producer",
            "--interaction" if item.category == "real" else "--converged",
            str(location.index),
            "--scene-cache",
            str(location.scene_cache),
            "--cache",
            str(directory.absolute()),
            f"--scenario={item.name}",
        ]
    )


def load_references(
    inputs: list[Input], cache: ReferenceCache
) -> list[PreparedReference]:
    """Load the whole selection before measurement, with no solver or Engine.

    Inputs are decoded in caller order and every owned source is closed.
    Equal simulator cache keys share one ReferenceResult object. All missing
    names/keys are collected into one FileNotFoundError, even after cache hits.
    Indexed scenes also get a producer command using their original index and
    numeric cache. No cache directory is created. Missing cache configuration raises
    ValueError. Loaded convergence errors must be finite and at most 2e-6;
    invalid convergence and other codec/I/O errors propagate immediately.
    Return ready references only when the entire selection succeeds. Both
    check-references and run_table use this preflight.
    """
    if cache.directory is None:
        raise ValueError("cache-only reference loading requires --reference-cache DIR")
    references: dict[str, ReferenceResult] = {}
    missing: list[tuple[Input, str]] = []
    prepared = []
    for item in inputs:
        case = item.build()
        with closing(case.source):
            physical_hash = digest(physical_input(case))
            oracle_hash = digest(physical_input(case, include_identity=False))
            key = reference_key(case.source, case.batch)
            wall_seconds = cpu_seconds = 0.0
            if key not in references:
                wall, cpu = perf_counter(), process_time()
                try:
                    reference = load_reference(cache.directory, case.source, case.batch)
                except FileNotFoundError:
                    missing.append((item, key))
                    continue
                wall_seconds, cpu_seconds = perf_counter() - wall, process_time() - cpu
                if (
                    not isfinite(reference.convergence_error)
                    or reference.convergence_error > 2e-6
                ):
                    raise ValueError(
                        f"reference convergence failed: {item.name}: {key}: {reference.convergence_error}"
                    )
                references[key] = reference
            prepared.append(
                PreparedReference(
                    item.name,
                    physical_hash,
                    oracle_hash,
                    key,
                    references[key],
                    wall_seconds,
                    cpu_seconds,
                )
            )
    if missing:
        details = ["reference cache miss:"]
        details.extend(f"{item.name}: {key}" for item, key in missing)
        details.append(
            "Obtain cost approval, then run the tests-side reference producer before measurement."
        )
        for item, _ in missing:
            if (command := _producer_command(item, cache.directory)) is not None:
                details.append(command)
        raise FileNotFoundError("\n".join(details))
    return prepared
