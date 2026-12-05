"""Stage the root pytest bootstrap for synthetic checkout tests."""

import shutil
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]


def install_pytest_checkout(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Stage the repo pytest bootstrap in an existing, writable root with no tests entry.

    Write an empty root __init__.py, copy pyproject.toml (overwriting any
    existing files at those two paths), and return the new root/tests directory
    populated with the local bootstrap files. Use monkeypatch to replace
    PYTHONPATH with the repo's lib path and unset PYTEST_ADDOPTS. Undoing
    monkeypatch restores the environment, not the files.

    Raise FileExistsError if root/tests already exists. Other filesystem
    errors also propagate, without rolling back files already written.
    """
    # Give copied conftests distinct importlib names in nested pytest sessions.
    # Process-scoped plugins keep their canonical names and share outer state.
    (root / "__init__.py").write_text("", encoding="utf-8")
    tests = root / "tests"
    tests.mkdir()
    for name in (
        "__init__.py",
        "conftest.py",
        "_blas_environment.py",
        "_cache_environment.py",
        "_failure_log.py",
        "_matplotlib_callbacks.py",
        "_qt_process.py",
        "_temp_directory_guard.py",
    ):
        shutil.copyfile(_REPO / "tests" / name, tests / name)
    shutil.copyfile(_REPO / "pyproject.toml", root / "pyproject.toml")

    # The child uses the copied tests package and the real product package.
    monkeypatch.setenv("PYTHONPATH", str(_REPO / "lib"))
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    return tests
