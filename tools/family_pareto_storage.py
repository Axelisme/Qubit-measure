"""Tools-owned benchmark/scene locations and cross-index selection policy."""

import subprocess
from collections.abc import Sequence
from pathlib import Path

from zcu_tools.simulate.evolution import (
    FROZEN_PHYSICAL_VERSION,
    SCENE_CACHE_VERSION,
    FrozenIndexEntry,
    read_frozen_index,
)


def _shared_directory(cwd: Path | None) -> Path:
    common = subprocess.check_output(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=cwd,
        text=True,
    ).strip()
    return Path(common).parent / ".agent_state" / "benchmark" / "family_pareto"


def local_data_directory() -> Path:
    """Create shared benchmark storage located through Git's absolute common dir.

    All worktrees share the main repository's .agent_state/benchmark/family_pareto.
    Git or filesystem errors propagate; no references are solved here.
    """
    directory = _shared_directory(None)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _library_directory() -> Path:
    return Path(__file__).resolve().parent / "data/family_pareto"


def _versioned_scenes(directory: Path) -> Path:
    return (
        directory
        / "scenes"
        / f"v{SCENE_CACHE_VERSION}-physical-v{FROZEN_PHYSICAL_VERSION}"
    )


def scene_cache_directory(override: Path | None = None) -> Path:
    """Resolve the versioned checkout library or an absolute explicit override.

    Relative overrides raise ValueError. Neither choice queries Git or creates
    directories. An override must contain payloads in the current physical format.
    """
    if override is not None:
        if not override.is_absolute():
            raise ValueError("--scene-cache must be an absolute path")
        return override
    return _versioned_scenes(_library_directory())


def shared_scene_cache_directory() -> Path:
    """Resolve the versioned local producer cache through Git's common dir.

    Do not create directories. Git lookup errors propagate.
    """
    return _versioned_scenes(_shared_directory(Path(__file__).parent))


def scene_index_paths(index: Path | None = None) -> tuple[Path, ...]:
    """Select one explicit index or the two tracked synthetic/real indexes."""
    if index is not None:
        return (index,)
    directory = _library_directory()
    return tuple(
        directory / f"frozen-{category}.index.json"
        for category in ("synthetic", "real")
    )


def indexed_scenes(paths: Sequence[Path]) -> tuple[tuple[Path, FrozenIndexEntry], ...]:
    """Read all identities before cache access, rejecting cross-index duplicates.

    Preserve index/record order. ValueError names ambiguous scenes and all their
    index sources even when no scenario selector was supplied. Codec failures
    propagate. No numeric source, policy or Engine is created.
    """
    entries = tuple(
        (path, entry) for path in paths for entry in read_frozen_index(path)
    )
    sources: dict[str, list[Path]] = {}
    for path, entry in entries:
        sources.setdefault(entry.name, []).append(path)
    duplicates = [
        f"Ambiguous scenario: {name}. Sources: {', '.join(map(str, values))}"
        for name, values in sources.items()
        if len(values) > 1
    ]
    if duplicates:
        raise ValueError("\n".join(duplicates))
    return entries


def missing_scene_command(error: FileNotFoundError, cache: Path) -> FileNotFoundError:
    """Add the tools producer instruction to a codec cache-miss diagnostic."""
    return FileNotFoundError(
        f"{error}\nPrepare scenes with: python -m tools.family_pareto_scenarios "
        f"--scene-cache {cache} (use --scenario NAME for one indexed scene)"
    )
