"""Stage the root pytest bootstrap for synthetic checkout tests."""

import shutil
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]


def install_pytest_checkout(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Copy the real pytest configuration and its local bootstrap into root."""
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
