"""Frozen scene consumers decode tool declarations without replaying builders."""

from contextlib import closing
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from zcu_tools.simulate.evolution import (
    FrozenIndexEntry,
    FrozenRecord,
    write_frozen_index,
    write_scene_record,
)

from tests.tools.family_pareto_support import make_scene
from tools import family_pareto_inputs
from tools.family_pareto_inputs import (
    Input,
    SceneDeclaration,
    UnknownScene,
    freeze_record,
    select_inputs,
)
from tools.family_pareto_storage import indexed_scenes


def _records(*names: str, default: bool = False) -> list[FrozenRecord]:
    return [
        freeze_record(
            Input(
                name, lambda: make_scene("idle_coherence"), "synthetic", default=default
            )
        )
        for name in names
    ]


def test_tracked_lists_give_the_default_scenes_in_index_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "scenes"
    paths = (tmp_path / "first.index.json", tmp_path / "second.index.json")
    (extra,) = _records("unselected")
    first, last = _records("b-default", "a-default", default=True)
    write_frozen_index(paths[0], [write_scene_record(cache, first)])
    write_frozen_index(
        paths[1], [write_scene_record(cache, record) for record in (extra, last)]
    )
    # Substitute the tracked lists, not the checkout's data.
    monkeypatch.setattr(family_pareto_inputs, "scene_index_paths", lambda index: paths)
    selected = select_inputs(scene_cache=cache)
    assert [item.name for item in selected] == ["b-default", "a-default"]
    (named,) = select_inputs(("unselected",), scene_cache=cache)
    assert named.name == "unselected"


def test_an_explicit_list_gives_all_scenes_or_the_named_ones(tmp_path: Path) -> None:
    cache, index = tmp_path / "scenes", tmp_path / "inputs.index.json"
    write_frozen_index(
        index, [write_scene_record(cache, r) for r in _records("one", "two", "three")]
    )
    everything = select_inputs(index=index, scene_cache=cache)
    assert [item.name for item in everything] == ["one", "two", "three"]
    named = select_inputs(("three", "one"), index=index, scene_cache=cache)
    assert [item.name for item in named] == ["one", "three"]
    with pytest.raises(UnknownScene, match="four.*Legal names: one, two, three"):
        select_inputs(("one", "four"), index=index, scene_cache=cache)


def test_a_missing_numeric_file_names_the_command_that_prepares_it(
    tmp_path: Path,
) -> None:
    index = tmp_path / "inputs.index.json"
    write_frozen_index(index, map(FrozenIndexEntry.from_record, _records("lost")))
    with pytest.raises(FileNotFoundError, match="tools.family_pareto_scenarios"):
        select_inputs(index=index, scene_cache=tmp_path / "scenes")


def test_a_name_in_two_lists_is_rejected_with_both_sources(tmp_path: Path) -> None:
    paths = [tmp_path / "first.index.json", tmp_path / "second.index.json"]
    for path in paths:
        write_frozen_index(path, map(FrozenIndexEntry.from_record, _records("same")))
    with pytest.raises(ValueError, match="Ambiguous scenario: same") as failure:
        indexed_scenes(paths)
    assert all(str(path) in str(failure.value) for path in paths)


def test_a_published_scene_reads_back_its_declaration_and_fresh_numbers(
    tmp_path: Path,
) -> None:
    def build() -> SceneDeclaration:
        scene = make_scene("idle_coherence")
        points = replace(scene.batch, points=np.array([7, 3]))
        return SceneDeclaration(scene.source, points)

    index, cache = tmp_path / "inputs.index.json", tmp_path / "scenes"
    declared = Input("ordered", build, category="real", default=True)
    write_frozen_index(index, [write_scene_record(cache, freeze_record(declared))])

    (item,) = select_inputs(index=index, scene_cache=cache)

    assert (item.name, item.category, item.default) == ("ordered", "real", True)
    first, second = item.build(), item.build()
    with closing(first.source), closing(second.source):
        np.testing.assert_array_equal(first.batch.points, [7, 3])
        assert first.source is not second.source


def test_freezing_a_scene_closes_its_model_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene = make_scene("idle_coherence")
    closed: list[bool] = []
    close = scene.source.close

    def observed_close() -> None:
        closed.append(True)
        close()

    monkeypatch.setattr(scene.source, "close", observed_close)
    freeze_record(Input("one", lambda: scene, "synthetic"))
    assert closed == [True]


def test_a_scene_file_with_other_metadata_fields_is_refused(tmp_path: Path) -> None:
    (record,) = _records("older")
    metadata = record.metadata
    assert isinstance(metadata, dict)
    older = FrozenRecord(record.name, record.physical, {**metadata, "companions": []})
    index, cache = tmp_path / "inputs.index.json", tmp_path / "scenes"
    write_frozen_index(index, [write_scene_record(cache, older)])
    with pytest.raises(ValidationError, match=r"companions\s+Extra inputs"):
        select_inputs(index=index, scene_cache=cache)
