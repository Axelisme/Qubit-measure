"""Command that freezes declared scenes and publishes their numbers."""

import argparse
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import get_args

import numba
from threadpoolctl import threadpool_limits
from zcu_tools.simulate.evolution import (
    FrozenIndexEntry,
    read_frozen_index,
    write_frozen_index,
    write_scene_record,
)

# Importing a scene module declares its scenes.
from tools import family_pareto_feature_scenes as family_pareto_feature_scenes
from tools import family_pareto_ftf_scenes as family_pareto_ftf_scenes
from tools.family_pareto_inputs import (
    Input,
    SceneCategory,
    freeze_record,
    published_scenes,
)
from tools.family_pareto_storage import (
    indexed_scenes,
    scene_cache_directory,
    shared_scene_cache_directory,
)


def prepare_scenes(
    scenes: Sequence[Input],
    indexes: Mapping[SceneCategory, Path],
    scene_cache: Path,
    *,
    update_index: bool = False,
) -> tuple[FrozenIndexEntry, ...]:
    """Rebuild scenes, compare them with their pins and write their numbers.

    indexes maps each category to its index. Without update_index every scene
    must match its pin. With it, changed scenes replace their row and new scenes
    are appended to the index of their category; other rows keep their place.
    The indexes are written only after every scene is built, so a failure leaves
    them unchanged. Numeric files written before a failure remain, and files of
    replaced identities are kept. Return the scenes' identities in order.

    Raise ValueError before building anything when a scene is not published and
    update_index is off, or is published under the other category. Raise it
    while building when a scene does not match its pin. Builder, codec and I/O
    errors propagate. Nothing is evolved or solved.
    """
    published = {
        entry.name: path for path, entry in indexed_scenes(tuple(indexes.values()))
    }
    for item in scenes:
        path = published.get(item.name)
        if path is None and not update_index:
            raise ValueError(f"{item.name} is not published; --update-index adds it")
        if path not in (None, indexes[item.category]):
            raise ValueError(
                f"{item.name} is declared {item.category} but published in {path}"
            )
    pins = {
        category: {entry.name: entry for entry in read_frozen_index(path)}
        for category, path in indexes.items()
    }
    prepared = []
    for item in scenes:
        record = freeze_record(item)
        entry, pin = (
            FrozenIndexEntry.from_record(record),
            pins[item.category].get(item.name),
        )
        if entry != pin and not update_index:
            raise ValueError(f"scene mismatch: {item.name}: {pin=} rebuilt={entry}")
        write_scene_record(scene_cache, record)
        action = "added" if pin is None else "verified" if entry == pin else "updated"
        print(json.dumps({"name": item.name, "action": action}), flush=True)
        pins[item.category][item.name] = entry
        prepared.append(entry)
    if update_index:
        changed = {item.category for item in scenes}
        for category, path in indexes.items():
            if category in changed:
                write_frozen_index(path, pins[category].values())
    return tuple(prepared)


def main(argv: list[str] | None = None) -> int:
    """Rebuild published scenes, or publish one, without timing or solving.

    argv omits the executable name. Without options, rebuild every scene in the
    two indexes of --index-dir and check it against its pin. --scenario picks one
    declared scene. --update-index accepts changed numbers and adds a scene that
    is not published yet. --scene-cache is the absolute output directory; without
    it the numbers go to the cache shared by all worktrees, not the checkout.
    Native libraries are limited to one thread, because the thread count can
    change the last digit and so the pin. Raise ValueError for a name without a
    declaration; prepare_scenes describes the other failures.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path(__file__).parent / "data/family_pareto",
    )
    parser.add_argument("--scene-cache", type=Path)
    parser.add_argument("--scenario")
    parser.add_argument("--update-index", action="store_true")
    args = parser.parse_args(argv)
    for library in ("OMP", "OPENBLAS", "MKL", "NUMBA"):
        os.environ[f"{library}_NUM_THREADS"] = "1"
    numba.set_num_threads(1)
    indexes: dict[SceneCategory, Path] = {
        category: args.index_dir / f"frozen-{category}.index.json"
        for category in get_args(SceneCategory)
    }
    names = (
        [entry.name for _, entry in indexed_scenes(tuple(indexes.values()))]
        if args.scenario is None
        else [args.scenario]
    )
    declared = published_scenes()
    if undeclared := [name for name in names if name not in declared]:
        raise ValueError(
            f"No declaration for: {', '.join(undeclared)}. "
            f"Declared names: {', '.join(declared)}"
        )
    cache = (
        shared_scene_cache_directory()
        if args.scene_cache is None
        else scene_cache_directory(args.scene_cache)
    )
    with threadpool_limits(limits=1):
        prepare_scenes(
            [declared[name] for name in names],
            indexes,
            cache,
            update_index=args.update_index,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
