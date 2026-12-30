"""Cache-only reference preflight for a complete measurement selection."""

from contextlib import closing
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from shlex import join

from zcu_tools.simulate.evolution import (
    ReferenceResult,
    digest,
    load_reference,
    physical_input,
    reference_key,
)

from tools.family_pareto_inputs import Input


@dataclass(frozen=True)
class PreparedReference:
    """One scene's ready reference.

    name identifies the scene. physical_sha256 identifies its numbers, including
    the model identity. Scenes with equal physics share one reference object.
    """

    name: str
    physical_sha256: str
    reference: ReferenceResult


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


def load_references(inputs: list[Input], directory: Path) -> list[PreparedReference]:
    """Load the whole selection before measurement, with no solver or Engine.

    directory holds the prepared references and is never created or written.
    Every built source is closed. All missing references are reported in one
    FileNotFoundError, with the producer command for each published scene.
    Raise ValueError when a reference's convergence error is not finite or is
    above 2e-6. Codec and I/O errors propagate. References are returned, in the
    order of inputs, only when the entire selection succeeds.
    """
    references: dict[str, ReferenceResult] = {}
    missing: list[tuple[Input, str]] = []
    prepared = []
    for item in inputs:
        scene = item.build()
        with closing(scene.source):
            identity = digest(physical_input(scene.source, scene.batch))
            key = reference_key(scene.source, scene.batch)
            if key not in references:
                try:
                    reference = load_reference(directory, scene.source, scene.batch)
                except FileNotFoundError:
                    missing.append((item, key))
                    continue
                error = reference.convergence_error
                if not isfinite(error) or error > 2e-6:
                    raise ValueError(
                        f"reference convergence failed: {item.name}: {key}: {error}"
                    )
                references[key] = reference
        prepared.append(PreparedReference(item.name, identity, references[key]))
    if missing:
        details = [
            "reference cache miss:",
            *(f"{item.name}: {key}" for item, key in missing),
            "Obtain cost approval, then run the tests-side reference producer "
            "before measurement.",
            *filter(None, (_producer_command(item, directory) for item, _ in missing)),
        ]
        raise FileNotFoundError("\n".join(details))
    return prepared
