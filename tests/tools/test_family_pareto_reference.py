"""Cache-only reference preflight for a complete scene selection."""

from contextlib import closing
from dataclasses import replace
from pathlib import Path
from shlex import split

import pytest
from zcu_tools.simulate.evolution import ModelSource, reference_key

from tests.tools.family_pareto_support import (
    make_scene,
    write_static_reference,
    write_test_index,
)
from tools.family_pareto_inputs import Input, Scene, select_inputs
from tools.family_pareto_reference import ReferenceCache, load_references


def test_preflight_reports_every_missing_reference_at_once(tmp_path: Path) -> None:
    def build(offset: float) -> Scene:
        scene = make_scene("idle_coherence")
        return replace(
            scene, batch=replace(scene.batch, end_ns=scene.batch.end_ns + offset)
        )

    inputs = [
        Input("hit", lambda: build(0), "cached"),
        Input("missing-second", lambda: build(1), "missing"),
        Input("missing-third", lambda: build(2), "missing"),
    ]
    write_static_reference(inputs[0], tmp_path)
    with pytest.raises(FileNotFoundError, match="reference cache miss") as failure:
        load_references(inputs, ReferenceCache(tmp_path))
    for item in inputs[1:]:
        scene = item.build()
        with closing(scene.source):
            key = reference_key(scene.source, scene.batch)
        assert f"{item.name}: {key}" in str(failure.value)


@pytest.mark.parametrize(
    ("category", "solver_option"),
    [("synthetic", "--converged"), ("real", "--interaction")],
)
def test_a_missing_reference_names_the_command_that_solves_it(
    tmp_path: Path, category: str, solver_option: str
) -> None:
    name, index = "idle fixture", tmp_path / "indexed scenes.json"
    write_test_index(
        [Input(name, lambda: make_scene("idle_coherence"), "tiny", category=category)],
        index,
    )
    scenes, empty = tmp_path / "scenes", tmp_path / "developer's empty cache"
    inputs = select_inputs(index=index, scene_cache=scenes)
    with pytest.raises(FileNotFoundError) as failure:
        load_references(inputs, ReferenceCache(empty))
    (command,) = [
        split(line)
        for line in str(failure.value).splitlines()
        if line.startswith("uv run ")
    ]
    assert command[command.index("-m") + 1 :] == [
        "tests.simulate.evolution.contract.family_pareto_reference_producer",
        solver_option,
        str(index),
        "--scene-cache",
        str(scenes),
        "--cache",
        str(empty),
        f"--scenario={name}",
    ]
    assert not empty.exists()


def test_scenes_that_differ_only_in_model_identity_share_one_reference(
    tmp_path: Path,
) -> None:
    def alternate_scene() -> Scene:
        scene = make_scene("linear_shaped")
        with closing(scene.source):
            model = replace(scene.source.model((0,)), identity="independent-namespace")
            source = ModelSource(scene.source.initial_density, lambda _: model)
        return replace(scene, source=source)

    inputs = [
        Input("linear", lambda: make_scene("linear_shaped"), "original"),
        Input("alternate", alternate_scene, "same physics, different model identity"),
    ]
    write_static_reference(inputs[0], tmp_path)
    first, second = load_references(inputs, ReferenceCache(tmp_path))
    assert first.physical_sha256 != second.physical_sha256
    assert first.reference is second.reference
