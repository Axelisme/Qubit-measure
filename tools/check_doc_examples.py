"""Check Python examples in tracked Markdown."""

import argparse
import ast
import json
import subprocess
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Set
from dataclasses import asdict, dataclass
from importlib import import_module
from pathlib import Path, PurePosixPath
from types import ModuleType

from markdown_it import MarkdownIt

type ImportResolver = Callable[[str, str | None], None]

_EXCLUDED = (
    "docs/adr/",
    "docs/discussions/",
    "docs/simulator-attempts/",
    "notebook_md/",
)


@dataclass(frozen=True)
class Violation:
    """An invalid example's repo-relative path, 1-based line, and diagnostic."""

    path: str
    line: int
    reason: str


def _local_imports(
    tree: ast.AST, repo_packages: Set[str]
) -> Iterator[tuple[int, str, str | None]]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.partition(".")[0] in repo_packages:
                    yield node.lineno, alias.name, None
        elif (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module is not None
            and node.module.partition(".")[0] in repo_packages
        ):
            for alias in node.names:
                yield node.lineno, node.module, alias.name


def _resolve_import(module_name: str, member: str | None) -> None:
    label = (
        f"import {module_name}"
        if member is None
        else f"from {module_name} import {member}"
    )
    try:
        if member is None:
            import_module(module_name)
            return
        # fromlist also lets Python load a package's child module on demand.
        module: ModuleType = __import__(module_name, fromlist=[member])
        names = getattr(module, "__all__", ()) if member == "*" else (member,)
        for name in names:
            getattr(module, name)
    except (Exception, SystemExit) as error:
        # Report initializer failures, including an attempted process exit.
        # Leave KeyboardInterrupt to the caller.
        raise ImportError(f"{label}: {type(error).__name__}: {error}") from error


def _check_block(
    source: str,
    path: str,
    fence_line: int,
    repo_packages: Set[str],
    resolve_import: ImportResolver,
) -> Iterator[Violation]:
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        yield Violation(
            path, fence_line + (error.lineno or 1), f"Python syntax: {error.msg}"
        )
        return
    for line, module_name, member in _local_imports(tree, repo_packages):
        try:
            resolve_import(module_name, member)
        except ImportError as error:
            yield Violation(path, fence_line + line, str(error))


def check_sources(
    sources: Mapping[str, str],
    repo_packages: Set[str],
    *,
    resolve_import: ImportResolver,
) -> tuple[Violation, ...]:
    """Check Markdown text mapped by repo-relative POSIX path in sources.

    Parse fences labeled exactly `python`; skip notebook sources and frozen
    documentation. For each absolute import whose top-level module is in
    repo_packages, call resolve_import(module_name, member). Pass None as
    the member for `import module` and the imported name (including `*`)
    for `from module import name`. The resolver returns None on success or
    raises ImportError with a diagnostic on failure. Other errors propagate.
    This function imports no modules from examples and runs no example code.

    Return violations ordered by document path and source line. A syntax
    error or an ImportError in one block does not stop other checks.
    """
    parser = MarkdownIt("commonmark")
    found: list[Violation] = []
    for path, source in sorted(sources.items()):
        if path.startswith(_EXCLUDED):
            continue
        for token in parser.parse(source):
            if token.type != "fence" or token.info.strip() != "python":
                continue
            if token.map is None:
                raise ValueError("Markdown fence has no source location")
            found.extend(
                _check_block(
                    token.content, path, token.map[0] + 1, repo_packages, resolve_import
                )
            )
    return tuple(sorted(found, key=lambda item: (item.path, item.line)))


def _repo_names(python_paths: Iterable[str]) -> frozenset[str]:
    names: set[str] = set()
    for path in python_paths:
        module = PurePosixPath(path)
        if module.parts[0] == "lib":
            module = module.relative_to("lib")
        top = module.stem if len(module.parts) == 1 else module.parts[0]
        if top.isidentifier():
            names.add(top)
    return frozenset(names)


def main(argv: list[str] | None = None) -> int:
    """Check tracked Markdown in --root, defaulting to this checkout.

    Print a JSON receipt to stdout and path:line diagnostics to stderr.
    Return 0 if all examples pass or 1 for violations. argv=None reads
    sys.argv. Git, decoding, and file-read errors propagate. Resolve imports
    with the target root and its lib/ on sys.path; call in an environment
    with the checkout's dependencies and no conflicting cached modules.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    root = parser.parse_args(argv).root.resolve()
    tracked = (
        subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--", "*.md", "*.py"],
            capture_output=True,
            check=True,
        )
        .stdout.decode("utf-8")
        .split("\0")
    )
    sources = {
        path: (root / path).read_text(encoding="utf-8")
        for path in tracked
        if path.endswith(".md") and not path.startswith(_EXCLUDED)
    }
    repo_packages = _repo_names(path for path in tracked if path.endswith(".py"))
    previous_path = sys.path[:]
    sys.path[:0] = [str(root), str(root / "lib")]
    try:
        found = check_sources(sources, repo_packages, resolve_import=_resolve_import)
    finally:
        sys.path[:] = previous_path

    receipt = {
        "status": "FAIL" if found else "PASS",
        "violation_count": len(found),
        "violations": [asdict(item) for item in found],
    }
    print(json.dumps(receipt, indent=2, sort_keys=True))
    for item in found:
        print(f"{item.path}:{item.line}: {item.reason}", file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
