"""Declare benchmark scenes, freeze them to numbers and read published ones back.

A scene module writes @published_scene on one function per scene. The producer
command in tools.family_pareto_scenarios freezes and publishes them. Comparisons
read the published numbers through select_inputs and import no scene module
(ADR-0072, numeric handoff of development tools).
"""

from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import Literal, TypedDict

from pydantic import ConfigDict, TypeAdapter, with_config
from zcu_tools.simulate.evolution import (
    FrozenRecord,
    ModelSource,
    TimelineBatch,
    physical_input,
    read_physical_input,
    read_scene_records,
)

from tools.family_pareto_storage import (
    indexed_scenes,
    missing_scene_command,
    scene_cache_directory,
    scene_index_paths,
)

SceneCategory = Literal["synthetic", "real"]


class UnknownScene(ValueError):
    """A requested scene name is not in the selected index."""


@dataclass(frozen=True)
class SceneDeclaration:
    """The numbers of one scene.

    source owns the model state; whoever built the scene closes it. batch holds
    the complete ordered points.
    """

    source: ModelSource
    batch: TimelineBatch


@dataclass(frozen=True)
class SceneLocation:
    """Absolute paths to the frozen index and numeric cache used to load a scene."""

    index: Path
    scene_cache: Path


@dataclass(frozen=True)
class Input:
    """One named scene. Each build() returns fresh numbers the caller must close.

    category picks the index that publishes it and the reference solver that
    suits it. default marks the scenes a comparison measures when it names none.
    location is where a published scene was read, or None for a declaration.
    """

    name: str
    build: Callable[[], SceneDeclaration]
    category: SceneCategory = "synthetic"
    default: bool = False
    location: SceneLocation | None = None


# Unknown fields mean a file from before these two were the whole format.
@with_config(ConfigDict(extra="forbid"))
class _SceneMetadata(TypedDict):
    category: SceneCategory
    default: bool


_DECLARED: dict[str, Input] = {}


def published_scene(
    name: str,
    *,
    default: bool = False,
    category: SceneCategory = "real",
) -> Callable[[Callable[[], SceneDeclaration]], Callable[[], SceneDeclaration]]:
    """Declare the decorated function as the scene called name.

    The function takes no argument and returns fresh numbers on each call. It
    runs only when the scene is published, not on import. Its docstring says why
    the scene exists. See Input for the other arguments. Raise ValueError on
    import when two scenes share a name.
    """

    def declare(
        build: Callable[[], SceneDeclaration],
    ) -> Callable[[], SceneDeclaration]:
        if name in _DECLARED:
            raise ValueError(f"two scenes are named {name}")
        _DECLARED[name] = Input(name, build, category, default)
        return build

    return declare


def published_scenes() -> Mapping[str, Input]:
    """Return the scenes declared by every scene module imported so far, by name."""
    return MappingProxyType(_DECLARED)


def freeze_record(item: Input) -> FrozenRecord:
    """Build one scene and return its numbers and metadata, closing the source.

    Nothing is evolved or written. Builder and serialization errors propagate.
    """
    scene = item.build()
    with closing(scene.source):
        metadata: _SceneMetadata = {
            "category": item.category,
            "default": item.default,
        }
        return FrozenRecord(
            item.name, physical_input(scene.source, scene.batch), {**metadata}
        )


def select_inputs(
    names: Sequence[str] = (),
    *,
    index: Path | None = None,
    scene_cache: Path | None = None,
) -> list[Input]:
    """Read published scenes in index order, without building any source.

    index names one identity list; None reads both tracked lists. names picks
    scenes. Without names, an explicit index gives all of its scenes and the
    tracked lists give those declared with default=True. scene_cache is an
    absolute directory that overrides the checkout's scene library.
    Each Input.build() returns fresh numbers; the caller closes their source.
    Raise UnknownScene for names that are not indexed, ValueError for a name
    that two lists share or a scene file with other metadata fields, and
    FileNotFoundError with the command that prepares missing numeric files.
    Codec errors propagate.
    """
    entries = indexed_scenes(scene_index_paths(index))
    if names:
        legal = [entry.name for _, entry in entries]
        if unknown := set(names).difference(legal):
            raise UnknownScene(
                f"Unknown scenario: {', '.join(sorted(unknown))}. "
                f"Legal names: {', '.join(legal)}"
            )
        entries = tuple(row for row in entries if row[1].name in names)
    cache = scene_cache_directory(scene_cache)
    try:
        records = read_scene_records(cache, (entry for _, entry in entries))
    except FileNotFoundError as error:
        raise missing_scene_command(error, cache) from error
    inputs = [
        _read_input(record, SceneLocation(path.absolute(), cache))
        for (path, _), record in zip(entries, records, strict=True)
    ]
    if names or index is not None:
        return inputs
    return [item for item in inputs if item.default]


def _read_input(record: FrozenRecord, location: SceneLocation) -> Input:
    metadata = TypeAdapter(_SceneMetadata).validate_python(record.metadata)
    return Input(
        record.name,
        partial(_read_scene, record),
        metadata["category"],
        metadata["default"],
        location,
    )


def _read_scene(record: FrozenRecord) -> SceneDeclaration:
    frozen = read_physical_input(record.physical)
    return SceneDeclaration(frozen.source, frozen.batch)
