"""Report violation-count increases between a candidate and its base.

An explicit base ref is resolved to its merge-base with HEAD, so newer work
on a moving base branch is not counted as a candidate change.

Ruff, Pyright, Radon and the file-size check report pre-existing violations. This
compares counts per (file, rule) on both trees and reports FAIL when a count
rises. File size contributes one violation per file over 1000 lines, not its
line count: growth of an already oversize file adds no violation. Radon counts
functions with CC > 20 per file, not their raw scores; score changes above the
threshold add no violation.

Count increases are review signals, not automatic delivery blockers. Reviewers
classify each increase as non-substantive or substantive, record accepted
non-substantive changes, and resolve or explain substantive problems. Import
contracts and pytest collection remain independent mandatory checks.

There is deliberately no baseline file. Git-detected renames transfer the old
file's counts to its new path; genuine additions still start at zero. A saved
path-keyed baseline would go stale during refactors.

Both sides are measured with the CANDIDATE's configuration: the base tree gets
the candidate's pyproject.toml copied in before it is measured. Otherwise
enabling a new rule would make every one of its findings look new, and the
ratchet would block the very change that turns a check on.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import _support
import check_quality
from quality_report import radon_findings
from suppression_comparison import IGNORE_KINDS, compare_ignores

_DEFAULT_BASE_BRANCH: Final = "main"
_TOOLS_DIR: Final = Path(__file__).resolve().parent
# The base tree's own pyproject.toml, kept beside the candidate's copy so that
# configuration-level suppressions can still be compared.
_BASE_CONFIG: Final = "pyproject.base.toml"


class RatchetError(RuntimeError):
    """Raised when the base tree or a detector cannot produce a comparison."""


@dataclass(frozen=True)
class Regression:
    """One (path, rule) whose violation count rose between base and candidate."""

    path: str
    rule: str
    before: int
    after: int

    @property
    def increase(self) -> int:
        """Return candidate count minus base count for this path/rule."""
        return self.after - self.before


def _git(root: Path, *args: str) -> str:
    completed = subprocess.run(
        ("git", *args), cwd=root, check=False, capture_output=True, text=True
    )
    if completed.returncode != 0:
        raise RatchetError(f"git {' '.join(args)} failed: {completed.stderr.strip()}")
    return completed.stdout


def resolve_base(root: Path, base: str | None) -> str:
    """Return HEAD's merge-base with the ref, ignoring later work on that ref."""
    if base is None:
        return _git(root, "merge-base", "HEAD", _DEFAULT_BASE_BRANCH).strip()
    try:
        return _support.merge_base(root, base)
    except _support.MergeBaseError as error:
        raise RatchetError(str(error)) from error


def changed_paths(root: Path, base: str) -> frozenset[str]:
    """Return every path the candidate touches, working tree included.

    The comparison includes uncommitted and untracked work, not only committed
    history, so the ratchet gives the same verdict before and after a commit.
    """
    names = set(_git(root, "diff", "--name-only", base).splitlines())
    names.update(_git(root, "ls-files", "--others", "--exclude-standard").splitlines())
    return frozenset(name for name in names if name)


def renamed_paths(root: Path, base: str) -> dict[str, str]:
    """Map a base path to its candidate path for Git-detected renames only.

    The lower similarity threshold covers test files whose imports changed during
    relocation. Split files still have one Git owner; other parts stay additions.
    """
    records = iter(
        _git(
            root,
            "diff",
            "--no-ext-diff",
            "--name-status",
            "-z",
            "--find-renames=20%",
            base,
            "--",
        )
        .rstrip("\0")
        .split("\0")
    )
    result: dict[str, str] = {}
    try:
        for status in records:
            if not status:
                continue
            source = next(records)
            if status.startswith(("R", "C")):
                destination = next(records)
                if status.startswith("R"):
                    result[source] = destination
    except StopIteration as error:
        raise RatchetError("git diff returned incomplete rename data") from error
    return result


def remap_counts(
    counts: Mapping[tuple[str, str], int], renames: Mapping[str, str]
) -> dict[tuple[str, str], int]:
    """Compare existing findings under the candidate name of their source file."""
    mapped: dict[tuple[str, str], int] = {}
    for (path, rule), count in counts.items():
        key = (renames.get(path, path), rule)
        mapped[key] = mapped.get(key, 0) + count
    return mapped


def _checked_python_paths(paths: Iterable[str]) -> tuple[str, ...]:
    return tuple(
        sorted(
            name
            for name in paths
            if name.endswith(".py") and name.split("/")[0] in _support.CHECKED_ROOTS
        )
    )


def changed_python_files(root: Path, base: str) -> tuple[str, ...]:
    """Return candidate-touched Python files under the checked roots."""
    return _checked_python_paths(changed_paths(root, base))


def extract_base_tree(root: Path, base: str, destination: Path) -> None:
    """Materialise `base` as a plain directory, with the candidate's config."""
    archive = destination / "base.tar"
    with archive.open("wb") as stream:
        completed = subprocess.run(
            ("git", "archive", "--format=tar", base),
            cwd=root,
            check=False,
            stdout=stream,
            stderr=subprocess.PIPE,
            text=False,
        )
    if completed.returncode != 0:
        raise RatchetError(f"git archive {base} failed")
    tree = destination / "tree"
    tree.mkdir()
    with tarfile.open(archive) as tar:
        tar.extractall(tree, filter="data")
    archive.unlink()
    extracted = tree / "pyproject.toml"
    if extracted.is_file():
        extracted.replace(tree / _BASE_CONFIG)
    shutil.copy2(root / "pyproject.toml", extracted)


def ruff_counts(tree: Path, files: Iterable[str]) -> Mapping[tuple[str, str], int]:
    """Return {(path, rule): count} from ruff over `files` that exist in `tree`."""
    present = [name for name in files if (tree / name).exists()]
    if not present:
        return {}
    completed = subprocess.run(
        ("ruff", "check", "--output-format", "json", "--no-cache", *present),
        cwd=tree,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode not in (0, 1):
        raise RatchetError(f"ruff failed in {tree}: {completed.stderr.strip()}")
    counts: collections.Counter[tuple[str, str]] = collections.Counter()
    for item in json.loads(completed.stdout or "[]"):
        path = Path(item["filename"])
        relative = path.relative_to(tree) if path.is_absolute() else path
        counts[(relative.as_posix(), item["code"] or "?")] += 1
    return counts


def pyright_counts(
    tree: Path, files: Iterable[str] | None
) -> Mapping[tuple[str, str], int]:
    """Count errors in existing files, or the configured whole tree for None.

    Both trees use the invoking worktree's interpreter and installed dependencies.
    The extracted base has no environment of its own.
    """
    present = (
        [name for name in files if (tree / name).exists()] if files is not None else []
    )
    if files is not None and not present:
        return {}
    completed = subprocess.run(
        (
            "pyright",
            *_support.PYRIGHT_THREADS,
            "--pythonpath",
            sys.executable,
            "--outputjson",
            *present,
        ),
        cwd=tree,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode not in (0, 1):
        raise RatchetError(f"pyright failed in {tree}: {completed.stderr.strip()}")
    try:
        diagnostics = json.loads(completed.stdout)["generalDiagnostics"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise RatchetError(f"pyright produced an invalid report in {tree}") from error
    if not isinstance(diagnostics, list):
        raise RatchetError(f"pyright produced invalid diagnostics in {tree}")
    counts: collections.Counter[tuple[str, str]] = collections.Counter()
    for item in diagnostics:
        if item.get("severity") != "error":
            continue
        path = Path(item["file"])
        relative = path.relative_to(tree) if path.is_absolute() else path
        counts[(relative.as_posix(), item.get("rule") or "?")] += 1
    return counts


def _pyright_base_cache_path(root: Path, base: str) -> Path:
    """Locate the shared cache entry for this full-tree analysis environment."""
    version = subprocess.run(
        ("pyright", "--version"),
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    if version.returncode != 0 or not version.stdout.strip():
        raise RatchetError(
            f"cannot determine Pyright version: {version.stderr.strip()}"
        )
    key = (
        "pyright-base-v1",
        base,
        hashlib.sha256((root / "pyproject.toml").read_bytes()).hexdigest(),
        hashlib.sha256((root / "uv.lock").read_bytes()).hexdigest(),
        version.stdout.strip(),
        platform.python_implementation(),
        platform.python_version(),
    )
    digest = hashlib.sha256(json.dumps(key).encode("utf-8")).hexdigest()
    common = Path(
        _git(root, "rev-parse", "--path-format=absolute", "--git-common-dir").strip()
    )
    return common.parent / ".agent_state" / "ratchet" / "cache" / f"{digest}.json"


def _read_pyright_base_cache(path: Path) -> Mapping[tuple[str, str], int] | None:
    """Treat missing, unreadable or malformed cache entries as misses."""
    try:
        payload: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("schema") != 1:
        return None
    entries = payload.get("counts")
    if not isinstance(entries, list):
        return None
    counts: dict[tuple[str, str], int] = {}
    for entry in entries:
        if not isinstance(entry, list) or len(entry) != 3:
            return None
        filename, rule, count = entry
        if (
            not isinstance(filename, str)
            or not isinstance(rule, str)
            or not filename
            or not rule
            or not isinstance(count, int)
            or isinstance(count, bool)
            or count < 0
            or (filename, rule) in counts
        ):
            return None
        counts[(filename, rule)] = count
    return counts


def _write_pyright_base_cache(
    path: Path, counts: Mapping[tuple[str, str], int]
) -> None:
    """Publish a complete entry atomically, including across concurrent worktrees."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(
                {
                    "schema": 1,
                    "counts": [
                        [name, rule, count]
                        for (name, rule), count in sorted(counts.items())
                    ],
                },
                stream,
            )
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def file_size_counts(tree: Path, files: Iterable[str]) -> Mapping[tuple[str, str], int]:
    """Return {(path, "lines"): 1} for checked files over 1000 lines.

    `tree` is the source root; `files` names paths relative to it. Missing files
    and files at or below the limit produce no entry. Each oversize file counts
    once regardless of its line count; the existing receipt rule stays "lines".
    """
    return {
        (str(item.path), "lines"): 1
        for item in check_quality.oversize_files(tree, paths=files)
    }


def radon_counts(tree: Path, files: Iterable[str]) -> Mapping[tuple[str, str], int]:
    """Count functions with CC > 20 per (path, cyclomatic-complexity).

    `tree` is the source root; `files` names repo-relative Python paths. Only
    lib/ and zcu_lab/ sources are measured, including recipes and workflows.
    Missing and scanner-excluded files are skipped. Methods and closures count
    independently, without class aggregates; asserts count toward CC.
    Raise RatchetError if Radon is unavailable or cannot analyze a source file.
    """
    try:
        findings = radon_findings(tree, paths=files, roots=("lib", "zcu_lab"))
    except (ImportError, OSError, ValueError, SyntaxError) as error:
        raise RatchetError(f"Radon failed in {tree}: {error}") from error
    return collections.Counter(
        (item.path, item.rule)
        for item in findings
        if int(item.details["complexity"]) > 20
    )


def path_correspondence_counts(
    tree: Path, files: Iterable[str]
) -> Mapping[tuple[str, str], int]:
    """Return {(test dir, "path-correspondence"): 1} for each violating directory.

    Unlike the others this rule is directory level, so it is compared over the
    whole tree rather than over the changed files: moving a test file can make a
    directory appear or disappear without that file being the one at fault.
    """
    del files
    return {
        (str(item.test_dir), "path-correspondence"): 1
        for item in check_quality.path_violations(tree)
    }


def test_structure_counts(
    tree: Path, files: Iterable[str]
) -> Mapping[tuple[str, str], int]:
    """Compare the whole test tree: new targets can resolve unchanged imports."""
    del files
    counts: dict[tuple[str, str], int] = {}
    try:
        found = check_quality.structure_findings(tree)
    except (OSError, SyntaxError, UnicodeError, ValueError) as error:
        raise RatchetError(f"test structure check failed: {error}") from error
    for item in found:
        if item.severity == "blocking":
            key = (item.path, item.rule)
            counts[key] = counts.get(key, 0) + 1
    return counts


def capability_counts(
    tree: Path, files: Iterable[str]
) -> Mapping[tuple[str, str], int]:
    """Return {(module, "capability:<name>"): call sites} for undeclared capabilities.

    Narrowed to the changed files: the unit is the module, and a module can only
    gain a capability by being edited.
    """
    return {
        (str(item.module), f"capability:{item.capability}"): item.uses
        for item in check_quality.undeclared_capabilities(tree, paths=files)
    }


def suppression_counts(
    tree: Path, files: Iterable[str]
) -> Mapping[tuple[str, str], int]:
    """Return {(path, "suppression:<kind>"): count} for the changed files.

    Silencing a finding is cheaper than fixing it, so the silencers are counted
    alongside the findings. Clearing a ruff violation with `# noqa` then trades one
    counted thing for another and the total does not fall.
    """
    counts = {
        (str(item.path), f"suppression:{item.kind}"): item.count
        for item in check_quality.suppressions(tree, paths=files)
        if not str(item.path).startswith("pyproject.toml[")
    }
    # Configuration entries are compared unconditionally. They are not keyed by a
    # source file, and one of them can silence a rule for a whole glob without
    # appearing anywhere near the code it covers. The base tree is read through its
    # own configuration, not the candidate's copy, or adding a per-file-ignore
    # would be invisible to the very check meant to see it.
    base_config = _BASE_CONFIG if (tree / _BASE_CONFIG).is_file() else "pyproject.toml"
    counts.update(
        {
            (str(item.path), f"suppression:{item.kind}"): item.count
            for item in check_quality.config_suppressions(tree, filename=base_config)
        }
    )
    return counts


def suppression_regressions(
    base_root: Path,
    candidate_root: Path,
    files: Iterable[str],
    renames: Mapping[str, str],
) -> tuple[Regression, ...]:
    """Compare ignore sites without trading deletions for new escape positions."""
    names = tuple(files)
    old_by_new = {new: old for old, new in renames.items()}
    base_files = tuple(old_by_new.get(name, name) for name in names)
    before = remap_counts(suppression_counts(base_root, base_files), renames)
    after = suppression_counts(candidate_root, names)
    positional_rules = {f"suppression:{kind}" for kind in IGNORE_KINDS}
    found = list(
        regressions(
            {
                key: count
                for key, count in before.items()
                if key[1] not in positional_rules
            },
            {
                key: count
                for key, count in after.items()
                if key[1] not in positional_rules
            },
        )
    )
    for name in names:
        old_path = base_root / old_by_new.get(name, name)
        new_path = candidate_root / name
        old_source = old_path.read_text(encoding="utf-8") if old_path.is_file() else ""
        new_source = new_path.read_text(encoding="utf-8") if new_path.is_file() else ""
        for site in compare_ignores(old_source, new_source):
            # This counts an introduced escape-site finding, not raw usage.
            found.append(
                Regression(
                    path=name,
                    rule=f"suppression:{site.kind}:{site.reason}@{site.line}",
                    before=0,
                    after=1,
                )
            )
    return tuple(sorted(found, key=lambda item: (-item.increase, item.path, item.rule)))


_DETECTORS: Final = {
    "capabilities": capability_counts,
    "suppressions": suppression_counts,
    "ruff": ruff_counts,
    "pyright": pyright_counts,
    "file-size": file_size_counts,
    "radon": radon_counts,
    "path-correspondence": path_correspondence_counts,
    "test-structure": test_structure_counts,
}


def regressions(
    before: Mapping[tuple[str, str], int], after: Mapping[tuple[str, str], int]
) -> tuple[Regression, ...]:
    """Return every (path, rule) whose count rose, worst increase first."""
    found = [
        Regression(path=path, rule=rule, before=before.get(key, 0), after=count)
        for key, count in after.items()
        for path, rule in (key,)
        if count > before.get(key, 0)
    ]
    return tuple(sorted(found, key=lambda item: (-item.increase, item.path, item.rule)))


def quality_settings(tree: Path, filename: str) -> dict[str, Any]:
    """Flatten quality settings for review, without guessing policy equivalence."""
    with (tree / filename).open("rb") as stream:
        tool = tomllib.load(stream).get("tool", {})
    settings: dict[str, Any] = {}

    def flatten(prefix: str, value: Any) -> None:
        if isinstance(value, dict) and value:
            for key, child in value.items():
                flatten(f"{prefix}.{key}", child)
        else:
            settings[prefix] = value

    for name in ("ruff", "pyright", "pytest"):
        if name in tool:
            flatten(f"pyproject.toml[tool.{name}]", tool[name])
    imports = tree / ".importlinter"
    if imports.is_file():
        settings[".importlinter"] = imports.read_text(encoding="utf-8")
    return settings


def _configuration_changes(
    base_tree: Path, candidate_tree: Path
) -> list[dict[str, object]]:
    """Compare flattened quality settings in an extracted base and candidate.

    Read the base's preserved pyproject.base.toml before the candidate's
    pyproject.toml, including each tree's optional .importlinter. Return changed
    entries in sorted path order, with path/before/after keys and None for a
    missing value. File-read and TOML parsing failures propagate unchanged.
    """
    before = quality_settings(base_tree, _BASE_CONFIG)
    after = quality_settings(candidate_tree, "pyproject.toml")
    return [
        {"path": key, "before": before.get(key), "after": after.get(key)}
        for key in sorted(before.keys() | after.keys())
        if before.get(key) != after.get(key)
    ]


# tolerated(radon): Keep changed/full Pyright, cache hits/misses, other detectors
# and configuration review in one temporary comparison lifetime so orchestration
# and error cleanup stay visible. Context/options wrappers or passing unstructured
# receipts would only move the remaining branches, not simplify them.
def run(
    root: Path,
    base: str | None,
    detectors: Iterable[str],
    *,
    full_pyright: bool = False,
) -> dict[str, Any]:
    """Compare the candidate Git worktree at root against a base revision.

    The baseline is HEAD's merge-base with the Git ref, or with main if base
    is None. Later work on a moving base branch does not affect the comparison.
    detectors is an ordered iterable of names: capabilities, suppressions, ruff, pyright,
    file-size, radon, path-correspondence or test-structure. full_pyright requires
    pyright among them and compares its configured whole tree instead of only
    changed Python files under the checked roots.

    Return base (resolved revision), changed_files (sorted Python paths),
    pyright_scope (changed/full), configuration_changes (sorted path/before/after
    entries), detectors (per-name regression_count and regressions containing
    path/rule/before/after), and status (FAIL for any regression, else PASS).
    Configuration differences alone do not change status.

    Invoke Git and the selected tools when comparison is needed. Extract the
    base under root/.agent_state/ratchet and remove its temporary directory on
    completion or failure. Both trees use the candidate's detector settings;
    read the original settings for review only when configuration is touched.
    RatchetError reports Git/detector failures or invalid full_pyright usage.
    Unknown detector names raise KeyError when dispatched. Filesystem, parsing
    and other unhandled collaborator errors propagate unchanged.

    Full Pyright caches base counts across worktrees and adds pyright_base
    (cache/computed) to the receipt; other detectors still compare changed files.
    """
    resolved = resolve_base(root, base)
    touched = changed_paths(root, resolved)
    files = _checked_python_paths(touched)
    renames = renamed_paths(root, resolved)
    old_by_new = {new: old for old, new in renames.items()}
    base_files = tuple(sorted({old_by_new.get(name, name) for name in files}))
    found: dict[str, tuple[Regression, ...]] = {}
    configuration_changes: list[dict[str, object]] = []
    selected = tuple(detectors)
    if full_pyright and "pyright" not in selected:
        raise RatchetError("--full-pyright requires the pyright detector")

    # pyproject.toml alone can widen a per-file-ignore or turn a Pyright rule off
    # repository-wide without touching one line of Python, so a candidate that
    # changes only the configuration still has to be judged.
    config_touched = bool({"pyproject.toml", ".importlinter"} & touched)
    cache_path = _pyright_base_cache_path(root, resolved) if full_pyright else None
    base_counts = (
        _read_pyright_base_cache(cache_path) if cache_path is not None else None
    )
    pyright_base = "cache" if base_counts is not None else "computed"
    needs_base_tree = (
        config_touched
        or any(name != "pyright" for name in selected)
        or base_counts is None
    )
    if files or config_touched or full_pyright:
        scratch_root = root / ".agent_state" / "ratchet"
        scratch_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="comparison-", dir=scratch_root
        ) as scratch:
            destination = Path(scratch)
            if needs_base_tree:
                extract_base_tree(root, resolved, destination)
            tree = destination / "tree"
            if config_touched:
                configuration_changes = _configuration_changes(tree, root)
            for name in selected:
                if name == "pyright" and full_pyright:
                    if base_counts is None:
                        base_counts = pyright_counts(tree, None)
                        if cache_path is not None:
                            _write_pyright_base_cache(cache_path, base_counts)
                    found[name] = regressions(
                        remap_counts(base_counts, renames),
                        pyright_counts(root, None),
                    )
                elif name == "suppressions":
                    found[name] = suppression_regressions(tree, root, files, renames)
                else:
                    detector = _DETECTORS[name]
                    found[name] = regressions(
                        remap_counts(detector(tree, base_files), renames),
                        detector(root, files),
                    )

    return {
        "base": resolved,
        "changed_files": list(files),
        "pyright_scope": "full" if full_pyright else "changed",
        **({"pyright_base": pyright_base} if full_pyright else {}),
        "configuration_changes": configuration_changes,
        "detectors": {
            name: {
                "regression_count": len(items),
                "regressions": [
                    {
                        "after": item.after,
                        "before": item.before,
                        "path": item.path,
                        "rule": item.rule,
                    }
                    for item in items
                ],
            }
            for name, items in found.items()
        },
        "status": "FAIL" if any(found.values()) else "PASS",
    }


def main(argv: list[str] | None = None) -> int:
    """Compare this checkout with --base and print a JSON regression receipt.

    None reads sys.argv. Compare with HEAD's merge-base with the given ref (or
    main by default), so a moving base branch does not add unrelated changes.
    --detector restricts checks and is repeatable; --full-pyright includes unchanged callers.
    Return 0 without increases, 1 with increases, or 2 if comparison fails.
    argparse handles help and invalid CLI syntax with SystemExit.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        default=None,
        help=(
            "compare with this ref's merge-base with HEAD, not a moving branch's tip "
            f"(default ref: {_DEFAULT_BASE_BRANCH})"
        ),
    )
    parser.add_argument(
        "--detector",
        action="append",
        choices=sorted(_DETECTORS),
        help="restrict to one detector; repeatable (default: all)",
    )
    parser.add_argument(
        "--full-pyright",
        action="store_true",
        help="compare whole-tree Pyright errors, including unchanged callers (slow)",
    )
    arguments = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    try:
        report = run(
            root,
            arguments.base,
            arguments.detector or sorted(_DETECTORS),
            full_pyright=arguments.full_pyright,
        )
    except RatchetError as error:
        print(f"ratchet failed: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 1 if report["status"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
