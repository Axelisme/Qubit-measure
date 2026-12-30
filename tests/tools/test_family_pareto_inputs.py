"""Frozen scene consumers decode tool declarations without replaying builders."""

from contextlib import closing
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from zcu_tools.simulate.evolution import (
    FrozenIndexEntry,
    FrozenRecord,
    physical_input,
    write_frozen_index,
    write_scene_record,
)

from tests.tools.family_pareto_support import make_scene
from tools import family_pareto_inputs
from tools.family_pareto_inputs import UnknownScene, select_inputs
from tools.family_pareto_storage import indexed_scenes


def _records(*names: str) -> list[FrozenRecord]:
    scene = make_scene("idle_coherence")
    with closing(scene.source):
        physical = physical_input(scene.source, scene.batch)
    return [
        FrozenRecord(name, physical, {"reason": name, "expected_families": ["t4"]})
        for name in names
    ]


def test_tracked_lists_give_the_default_scenes_in_index_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "scenes"
    paths = (tmp_path / "first.index.json", tmp_path / "second.index.json")
    last, extra, first = _records("a-default", "unselected", "b-default")
    write_frozen_index(paths[0], [write_scene_record(cache, first)])
    # The unselected scene has no numeric file, so reading it would fail.
    write_frozen_index(
        paths[1], [FrozenIndexEntry.from_record(extra), write_scene_record(cache, last)]
    )
    # Substitute the default selection, not the checkout's data or paths.
    monkeypatch.setattr(family_pareto_inputs, "scene_index_paths", lambda index: paths)
    monkeypatch.setattr(
        family_pareto_inputs, "DEFAULT_SCENES", ("a-default", "b-default")
    )
    selected = select_inputs(scene_cache=cache)
    assert [item.name for item in selected] == ["b-default", "a-default"]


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


def test_selected_inputs_keep_declarations_and_build_fresh_owned_scenes(
    tmp_path: Path,
) -> None:
    scene = make_scene("idle_coherence")
    with closing(scene.source):
        first = FrozenRecord(
            "first",
            physical_input(scene.source, scene.batch),
            {"reason": "idle", "expected_families": ["t4"]},
        )
        second = FrozenRecord(
            "second",
            physical_input(scene.source, replace(scene.batch, points=np.array([7, 3]))),
            {
                "reason": "ordered fixture",
                "expected_families": ["dop853"],
                "category": "real",
                "companions": ["t4"],
                "companions_by_target": {"dop853": []},
                "expected_routes": {"dop853": {"t4": [2, 3.0]}},
                "metadata": {"axis": "ordered"},
                "manifest": {"fixture": "small"},
            },
        )
    index, cache = tmp_path / "inputs.index.json", tmp_path / "scenes"
    write_frozen_index(
        index, [write_scene_record(cache, record) for record in (first, second)]
    )

    items = select_inputs(index=index, scene_cache=cache)

    assert [item.name for item in items] == ["first", "second"]
    assert items[0].reason == "idle"
    assert items[0].category == "synthetic"
    assert items[1].category == "real"
    assert items[1].metadata == {"axis": "ordered"}
    assert items[1].manifest == {"fixture": "small"}
    assert items[1].expected_routes == {"dop853": {"t4": (2, 3.0)}}
    assert items[1].companions_for("other") == ("t4",)
    assert items[1].companions_for("dop853") == ()
    original, fresh, other = (items[index].build() for index in (0, 0, 1))
    with closing(original.source), closing(fresh.source), closing(other.source):
        assert original.name == "first"
        assert original.families == ("t4",)
        assert other.name == "second"
        assert other.families == ("dop853",)
        np.testing.assert_array_equal(original.batch.points, [0, 1])
        np.testing.assert_array_equal(other.batch.points, [7, 3])
        assert original.source is not fresh.source
