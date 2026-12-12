"""Tool-test Scene fixtures backed by the existing small numeric test models."""

from contextlib import closing
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from zcu_tools.simulate import routing
from zcu_tools.simulate.evolution import (
    Engine,
    ReferenceResult,
    write_frozen_index,
    write_reference,
    write_scene_record,
)
from zcu_tools.simulate.routing import RoutingHistory

from tests.simulate.evolution.contract.accuracy_cases import accuracy_case, history_case
from tools.family_pareto_inputs import Input, Scene, freeze_records
from tools.git_provenance import TestedState

PARETO_TESTED_STATE = TestedState(
    "fixture-head", "fixture-tree", True, "/fixture/checkout"
)


def static_density(scene: Scene) -> NDArray[np.complex128]:
    """Repeat the initial density for tests that do not need numerical evolution."""
    return np.repeat(
        scene.source.initial_density[None], len(scene.batch.points), axis=0
    )


def make_scene(name: str) -> Scene:
    """Build a tool-owned record for a small accuracy fixture; caller closes source."""
    case = accuracy_case(name)
    return Scene(case.name, case.source, case.batch, case.families)


def engine_reference(scene: Scene) -> ReferenceResult:
    """Return small consumer-test data, not an independent accuracy oracle.

    Use a fixed exact-family fixture policy, independent of consumer --families.
    The zero convergence_error is a test-data sentinel, not solver evidence.
    The caller owns scene.source; this function closes its own Engine.
    """
    with closing(Engine(1)) as engine:
        return ReferenceResult(
            routing.evolve(
                engine, scene.source, [scene.batch], families=("t4", "t6", "dop853")
            ).densities,
            0.0,
        )


def write_static_reference(item: Input, directory: Path) -> str:
    """Write a reference fixture without calling the solver or Engine."""
    scene = item.build()
    with closing(scene.source):
        return write_reference(
            directory,
            scene.source,
            scene.batch,
            ReferenceResult(static_density(scene), 0.0),
        )


def write_test_cache(inputs: list[Input], directory: Path) -> None:
    """Write prepared tiny synthetic consumer fixtures to a test-owned cache.

    No independent solver runs. Every source is fresh and closed before return.
    """
    for item in inputs:
        scene = item.build()
        with closing(scene.source):
            write_reference(
                directory, scene.source, scene.batch, engine_reference(scene)
            )


def write_test_index(inputs: list[Input], path: Path) -> None:
    """Write tiny indexed records into the test-owned sibling scenes directory."""
    write_frozen_index(
        path,
        (
            write_scene_record(path.parent / "scenes", record)
            for record in freeze_records(inputs)
        ),
    )


def make_history_scene(count: int, history: RoutingHistory) -> Scene:
    """Build a tool Scene borrowing the caller's history; caller closes source."""
    case = history_case(count, history)
    return Scene(case.name, case.source, case.batch, case.families)
