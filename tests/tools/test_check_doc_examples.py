"""Python example checks through synthetic Markdown and packages."""

import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from check_doc_examples import check_sources, main


def _unexpected_import(module: str, member: str | None) -> None:
    raise AssertionError(f"Unexpected import: {module}, {member}")


def test_syntax_error_points_to_the_markdown_line() -> None:
    sources = {"guide.md": "# Guide\n\n```python\nvalue = 1\nvalue =\n```\n"}

    (item,) = check_sources(sources, set(), resolve_import=_unexpected_import)

    assert (item.path, item.line) == ("guide.md", 5)
    assert "syntax" in item.reason.lower()


def test_only_live_python_fences_are_checked() -> None:
    broken = "```python\nx =\n```\n"
    sources = {
        "docs/adr/example.md": broken,
        "docs/discussions/example.md": broken,
        "docs/simulator-attempts/example.md": broken,
        "notebook_md/example.md": broken,
        "docs/guide.md": (
            "```python fragment\nx =\n```\n"
            "````markdown\n" + broken + "````\n"
            "> ~~~python\n"
            "> valid = 1\n"
            "> ~~~\n"
        ),
    }

    assert check_sources(sources, set(), resolve_import=_unexpected_import) == ()


@pytest.fixture
def repo_package(tmp_path: Path) -> Iterator[str]:
    name = "example_check_fixture"
    package = tmp_path / "lib" / name
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("exported = 1\n", encoding="utf-8")
    (package / "child.py").write_text("value = 2\n", encoding="utf-8")
    (package / "broken.py").write_text(
        "raise RuntimeError('synthetic import failed')\n", encoding="utf-8"
    )
    for code in (0, 7):
        (package / f"exit_{code}.py").write_text(
            f"raise SystemExit({code})\n", encoding="utf-8"
        )
    try:
        yield name
    finally:
        for module in tuple(sys.modules):
            if module == name or module.startswith(f"{name}."):
                del sys.modules[module]


def test_check_sources_uses_the_resolver_only_for_absolute_repo_imports() -> None:
    sources = {
        "guide.md": (
            "```python\n"
            "import local_pkg as package, local_pkg.missing\n"
            "from local_pkg import exported, child, absent\n"
            "from local_pkg.child import value\n"
            "if False:\n"
            "    import local_pkg.broken\n"
            "import external_example_dependency.not_installed\n"
            "from external_example_dependency import missing\n"
            "from .local_pkg import relative_name\n"
            "raise AssertionError('The example body must never run')\n"
            "```\n"
        ),
    }
    calls: set[tuple[str, str | None]] = set()
    errors: dict[tuple[str, str | None], str] = {
        ("local_pkg.missing", None): "missing module",
        ("local_pkg", "absent"): "missing member",
        ("local_pkg.broken", None): "synthetic import failed",
    }

    def resolve(module: str, member: str | None) -> None:
        calls.add((module, member))
        if (module, member) in errors:
            raise ImportError(errors[module, member])

    violations = check_sources(sources, {"local_pkg"}, resolve_import=resolve)

    assert calls == {
        ("local_pkg", None),
        ("local_pkg.missing", None),
        ("local_pkg", "exported"),
        ("local_pkg", "child"),
        ("local_pkg", "absent"),
        ("local_pkg.child", "value"),
        ("local_pkg.broken", None),
    }
    assert [(item.path, item.line, item.reason) for item in violations] == [
        ("guide.md", 2, "missing module"),
        ("guide.md", 3, "missing member"),
        ("guide.md", 6, "synthetic import failed"),
    ]


@pytest.mark.parametrize(
    ("statement", "diagnostic"),
    [
        ("import {pkg}", None),
        ("import {pkg}.missing", "ModuleNotFoundError"),
        ("from {pkg} import absent", "AttributeError"),
        ("import {pkg}.broken", "RuntimeError: synthetic import failed"),
        ("from {pkg} import exit_0", "SystemExit: 0"),
        ("import {pkg}.exit_7", "SystemExit: 7"),
    ],
)
def test_main_reports_only_tracked_examples_and_returns_check_status(
    tmp_path: Path,
    repo_package: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    statement: str,
    diagnostic: str | None,
) -> None:
    import_line = statement.format(pkg=repo_package)
    example = (
        "```python\n"
        f"{import_line}\n"
        f"from {repo_package} import exported, child\n"
        f"from {repo_package}.child import value\n"
        "```\n"
    )
    if diagnostic is not None:
        example += "\n```python\nx =\n```\n"
    (tmp_path / "guide.md").write_text(example, encoding="utf-8")
    (tmp_path / "draft.md").write_text("```python\nx =\n```\n", encoding="utf-8")
    tracked = f"guide.md\0lib/{repo_package}/__init__.py\0".encode()
    # main has no Git runner injection; substitute its tracked-path boundary.
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda command, **_kwargs: subprocess.CompletedProcess(
            command, 0, stdout=tracked, stderr=b""
        ),
    )

    broken = diagnostic is not None
    assert main(["--root", str(tmp_path)]) == int(broken)
    captured = capsys.readouterr()
    receipt = json.loads(captured.out)
    assert receipt["status"] == ("FAIL" if broken else "PASS")
    expected = [("guide.md", 2)] if broken else []
    if diagnostic is not None:
        expected.append(("guide.md", 8))
        assert diagnostic in captured.err
        assert "guide.md:8: Python syntax:" in captured.err
    assert receipt["violation_count"] == len(expected)
    assert [(item["path"], item["line"]) for item in receipt["violations"]] == expected
    if broken:
        assert f"guide.md:2: {import_line}" in captured.err
    else:
        assert captured.err == ""
