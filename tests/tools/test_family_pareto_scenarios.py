"""Publishing declared scenes: one declaration, checked pins, no partial index."""

import os
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numba
import pytest
from zcu_tools.simulate.evolution import (
    FrozenIndexEntry,
    read_frozen_index,
    read_scene_records,
)

from tools.family_pareto_inputs import (
    Input,
    SceneCategory,
    SceneDeclaration,
    published_scene,
    published_scenes,
    select_inputs,
)
from tools.family_pareto_scenarios import main, prepare_scenes

IDLE = "idle_coherence"
DRIVEN = "feature_single_slow_constant"


@pytest.fixture(autouse=True)
def restore_native_threads(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Undo the single-thread setting that the command makes for its process."""
    for name in ("OMP", "OPENBLAS", "MKL", "NUMBA"):
        variable = f"{name}_NUM_THREADS"
        monkeypatch.setenv(variable, os.environ.get(variable, "1"))
    mask = numba.get_num_threads()
    yield
    numba.set_num_threads(mask)


@pytest.fixture
def indexes(tmp_path: Path) -> dict[SceneCategory, Path]:
    """Publish one synthetic and one real scene into a test-owned library."""
    paths: dict[SceneCategory, Path] = {
        "synthetic": tmp_path / "frozen-synthetic.index.json",
        "real": tmp_path / "frozen-real.index.json",
    }
    for path in paths.values():
        path.write_text('{"version": 2, "physical_version": 4, "inputs": []}')
    for name in (IDLE, DRIVEN):
        assert _publish(tmp_path, "--scenario", name, "--update-index") == 0
    return paths


def _publish(directory: Path, *options: str) -> int:
    return main(
        ["--index-dir", str(directory), "--scene-cache", str(directory / "scenes")]
        + list(options)
    )


def _pins(
    indexes: dict[SceneCategory, Path],
) -> dict[SceneCategory, tuple[FrozenIndexEntry, ...]]:
    return {category: read_frozen_index(path) for category, path in indexes.items()}


def _forbidden() -> SceneDeclaration:
    raise AssertionError("a rejected selection must fail before any model work")


def test_two_scenes_cannot_share_a_name() -> None:
    with pytest.raises(ValueError, match=IDLE):
        published_scene(IDLE)(_forbidden)
    assert published_scenes()[IDLE].build is not _forbidden


def test_publishing_adds_a_scene_once_to_the_index_of_its_category(
    tmp_path: Path, indexes: dict[SceneCategory, Path]
) -> None:
    first = _pins(indexes)
    assert [entry.name for entry in first["synthetic"]] == [IDLE]
    assert [entry.name for entry in first["real"]] == [DRIVEN]
    (item,) = select_inputs(index=indexes["real"], scene_cache=tmp_path / "scenes")
    assert (item.category, item.default) == ("real", True)

    assert _publish(tmp_path, "--scenario", DRIVEN, "--update-index") == 0
    assert _pins(indexes) == first


def test_a_rebuild_covers_the_published_scenes_and_restores_lost_numbers(
    tmp_path: Path,
    indexes: dict[SceneCategory, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    pins = _pins(indexes)
    for path in (tmp_path / "scenes").iterdir():
        path.unlink()
    capsys.readouterr()
    assert _publish(tmp_path) == 0
    assert [IDLE in line for line in capsys.readouterr().out.splitlines()[-2:]] == [
        True,
        False,
    ]
    assert _pins(indexes) == pins
    for entries in pins.values():
        assert len(read_scene_records(tmp_path / "scenes", entries)) == 1


def test_changed_numbers_are_refused_until_the_index_is_updated(
    tmp_path: Path, indexes: dict[SceneCategory, Path]
) -> None:
    scenes, pins = tmp_path / "scenes", _pins(indexes)
    changed = [replace(published_scenes()[IDLE], default=False)]
    with pytest.raises(ValueError, match=f"mismatch.*{IDLE}"):
        prepare_scenes(changed, indexes, scenes)
    assert _pins(indexes) == pins

    updated = prepare_scenes(changed, indexes, scenes, update_index=True)
    assert _pins(indexes) == {"synthetic": updated, "real": pins["real"]}
    # The replaced identity stays readable for anyone who still holds its pin.
    for entries in (pins["synthetic"], updated):
        assert read_scene_records(scenes, entries)[0].name == IDLE


@pytest.mark.parametrize(
    ("name", "advice"),
    [
        ("not-declared", "No declaration"),
        ("feature_single_plateau_long", "--update-index"),
    ],
)
def test_an_unpublished_name_needs_a_declaration_and_an_explicit_update(
    tmp_path: Path, indexes: dict[SceneCategory, Path], name: str, advice: str
) -> None:
    pins = _pins(indexes)
    with pytest.raises(ValueError, match=f"{advice}.*{name}|{name}.*{advice}"):
        _publish(tmp_path, "--scenario", name)
    assert _pins(indexes) == pins


def test_a_published_name_without_a_declaration_stops_the_rebuild(
    tmp_path: Path, indexes: dict[SceneCategory, Path]
) -> None:
    text = indexes["real"].read_text()
    indexes["real"].write_text(text.replace(DRIVEN, "declaration-was-deleted"))
    with pytest.raises(ValueError, match="declaration-was-deleted"):
        _publish(tmp_path)


def test_a_scene_cannot_move_to_the_other_index(
    tmp_path: Path, indexes: dict[SceneCategory, Path]
) -> None:
    pins = _pins(indexes)
    moved = Input(IDLE, _forbidden, category="real")
    with pytest.raises(ValueError, match=f"{IDLE}.*synthetic"):
        prepare_scenes([moved], indexes, tmp_path / "scenes", update_index=True)
    assert _pins(indexes) == pins


def test_no_index_changes_until_every_selected_scene_is_built(
    tmp_path: Path, indexes: dict[SceneCategory, Path]
) -> None:
    def failed_build() -> SceneDeclaration:
        raise RuntimeError("second builder failed")

    pins = _pins(indexes)
    scenes = [
        replace(published_scenes()[IDLE], default=False),
        Input("broken", failed_build, category="real"),
    ]
    with pytest.raises(RuntimeError, match="second builder failed"):
        prepare_scenes(scenes, indexes, tmp_path / "scenes", update_index=True)
    assert _pins(indexes) == pins
