"""Python example checks through synthetic Markdown and packages."""

import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from check_doc_examples import check_sources, main


def test_syntax_error_points_to_the_markdown_line() -> None:
    sources = {"guide.md": "# Guide\n\n```python\nvalue = 1\nvalue =\n```\n"}

    (item,) = check_sources(sources, set())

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

    assert check_sources(sources, set()) == ()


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
    try:
        yield name
    finally:
        for module in tuple(sys.modules):
            if module == name or module.startswith(f"{name}."):
                del sys.modules[module]


def test_imports_resolve_repo_modules_and_exported_names(
    repo_package: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(tmp_path / "lib"))
    sources = {
        "guide.md": (
            "```python\n"
            f"import {repo_package} as package, {repo_package}.missing\n"
            f"from {repo_package} import exported, child, absent\n"
            f"from {repo_package}.child import value\n"
            "if False:\n"
            f"    import {repo_package}.broken\n"
            "import external_example_dependency.not_installed\n"
            "from external_example_dependency import missing\n"
            "raise AssertionError('The example body must never run')\n"
            "```\n"
        ),
    }

    violations = check_sources(sources, {repo_package})

    assert [(item.path, item.line) for item in violations] == [
        ("guide.md", 2),
        ("guide.md", 3),
        ("guide.md", 6),
    ]
    assert f"{repo_package}.missing" in violations[0].reason
    assert "absent" in violations[1].reason
    assert "synthetic import failed" in violations[2].reason


@pytest.mark.parametrize("imported_name", ["absent", "exported"])
def test_main_reports_only_tracked_examples_and_returns_check_status(
    tmp_path: Path,
    repo_package: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    imported_name: str,
) -> None:
    (tmp_path / "guide.md").write_text(
        f"```python\nfrom {repo_package} import {imported_name}\n```\n",
        encoding="utf-8",
    )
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

    broken = imported_name == "absent"
    assert main(["--root", str(tmp_path)]) == int(broken)
    captured = capsys.readouterr()
    receipt = json.loads(captured.out)
    assert receipt["status"] == ("FAIL" if broken else "PASS")
    assert receipt["violation_count"] == int(broken)
    assert [(item["path"], item["line"]) for item in receipt["violations"]] == (
        [("guide.md", 2)] if broken else []
    )
    if broken:
        assert f"guide.md:2: from {repo_package} import absent" in captured.err
    else:
        assert captured.err == ""
