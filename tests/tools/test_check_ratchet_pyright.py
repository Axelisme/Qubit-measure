"""Shared full-tree Pyright baseline cache and receipt contracts."""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import check_ratchet as ratchet
import pytest


@dataclass
class RatchetCommands:
    """Synthetic Git and detector boundary with a fixed base tree and live candidate."""

    root: Path
    common: Path
    base_tree: Path
    base: str = "a" * 40
    version: str = "pyright 1.1.411\n"
    before: int = 1
    after: int = 1
    candidate_failure: bool = False
    changed: str = "lib/source.py\n"

    def run(
        self,
        command: tuple[str, ...],
        *,
        cwd: Path,
        stdout: BinaryIO | None = None,
        **_kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        """Return synthetic tool reports or stream the base snapshot as a tar."""
        output = ""
        code = 0
        candidate = cwd == self.root
        match command:
            case ("pyright", *options) if "--version" in options:
                output = self.version
            case ("pyright", *options) if "--outputjson" in options:
                count = self.after if candidate else self.before
                output = json.dumps(
                    {
                        "generalDiagnostics": [
                            {
                                "file": str(cwd / "lib/source.py"),
                                "severity": "error",
                                "rule": "reportArgumentType",
                            }
                            for _ in range(count)
                        ]
                        + [{"file": "lib/source.py", "severity": "warning"}]
                    }
                )
                code = 2 if candidate and self.candidate_failure else int(count > 0)
            case ("git", "archive", *_):
                assert stdout is not None
                with tarfile.open(fileobj=stdout, mode="w|") as archive:
                    for path in self.base_tree.iterdir():
                        archive.add(path, arcname=path.name)
            case ("git", "rev-parse", *options) if "--git-common-dir" in options:
                output = str(self.common) + "\n"
            case ("git", "merge-base", *_):
                output = self.base + "\n"
            case ("git", "diff", *options) if "--name-only" in options:
                output = self.changed
            case ("git", "diff", *options) if "--name-status" in options:
                pass  # No rename records.
            case ("git", "ls-files", *options) if {"--others", "-o"}.intersection(
                options
            ):
                pass  # No untracked files.
            case ("ruff", "check", *_):
                output = json.dumps(
                    [{"filename": str(cwd / "lib/source.py"), "code": "F401"}]
                    * (2 if candidate else 1)
                )
                code = 1
            case _:
                raise AssertionError(f"Unexpected command: {command}")
        return subprocess.CompletedProcess(command, code, output, "synthetic failure")

    def compare(self, *, base: str = "HEAD") -> dict[str, object]:
        """Compare whole-tree reports through the public ratchet interface."""
        return ratchet.run(self.root, base, ("pyright",), full_pyright=True)


@pytest.fixture
def commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RatchetCommands:
    base_tree = tmp_path / "base"
    (base_tree / "lib").mkdir(parents=True)
    (base_tree / "lib/source.py").write_text("value = 1\n", encoding="utf-8")
    (base_tree / "pyproject.toml").write_text(
        "[tool.pyright]\ntypeCheckingMode = 'basic'\n", encoding="utf-8"
    )
    (base_tree / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    root = tmp_path / "main"
    shutil.copytree(base_tree, root)
    common = root / ".git"
    common.mkdir()
    boundary = RatchetCommands(root, common, base_tree)
    monkeypatch.setattr(subprocess, "run", boundary.run)
    return boundary


@pytest.fixture
def cli_args(commands: RatchetCommands, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    # CLI arguments cannot select a checkout; keep its config and cache in tmp_path.
    monkeypatch.setattr(
        ratchet, "__file__", str(commands.root / "tools/check_ratchet.py")
    )
    return ["--base", "HEAD", "--detector", "pyright", "--full-pyright"]


def _one_regression(rule: str, before: int, after: int) -> dict[str, object]:
    return {
        "regression_count": 1,
        "regressions": [
            {"path": "lib/source.py", "rule": rule, "before": before, "after": after}
        ],
    }


def test_full_comparison_reuses_counts_but_always_checks_candidate(
    commands: RatchetCommands,
) -> None:
    cold = commands.compare()
    assert cold["base"] == commands.base
    assert cold["changed_files"] == ["lib/source.py"]
    assert cold["pyright_scope"] == "full"
    assert cold["pyright_base"] == "computed"
    assert cold["configuration_changes"] == []
    assert cold["detectors"] == {"pyright": {"regression_count": 0, "regressions": []}}
    assert cold["status"] == "PASS"

    # A fresh baseline would hide the candidate regression; the hot run must use 1.
    commands.before, commands.after = 3, 2
    hot = commands.compare()
    assert hot["pyright_base"] == "cache"
    assert hot["status"] == "FAIL"
    assert hot["detectors"] == {"pyright": _one_regression("reportArgumentType", 1, 2)}

    for before, after in ((3, 4), (4, 5)):
        commands.before, commands.after = before, after
        changed = ratchet.run(commands.root, "HEAD", ("pyright",))
        assert changed["pyright_scope"] == "changed"
        assert changed["detectors"] == {
            "pyright": _one_regression("reportArgumentType", before, after)
        }


@pytest.mark.parametrize("component", ["base", "config", "lock", "pyright", "python"])
def test_each_cache_key_component_invalidates_the_baseline(
    commands: RatchetCommands, monkeypatch: pytest.MonkeyPatch, component: str
) -> None:
    commands.compare()
    assert commands.compare()["pyright_base"] == "cache"
    if component == "base":
        commands.base = "b" * 40
    elif component == "config":
        (commands.root / "pyproject.toml").write_text(
            "[tool.pyright]\ntypeCheckingMode = 'strict'\n", encoding="utf-8"
        )
    elif component == "lock":
        (commands.root / "uv.lock").write_text("version = 2\n", encoding="utf-8")
    elif component == "pyright":
        commands.version = "pyright 1.1.412\n"
    else:
        monkeypatch.setattr(platform, "python_version", lambda: "99.0.0")
    commands.before, commands.after = 2, 3
    changed = commands.compare()
    assert changed["pyright_base"] == "computed"
    assert changed["detectors"] == {
        "pyright": _one_regression("reportArgumentType", 2, 3)
    }


@pytest.mark.parametrize(
    "corrupt",
    [
        b"not json",
        b"\xff",
        b"null",
        b"{}",
        b"[]",
        b'{"schema":1,"counts":[["lib/source.py","reportArgumentType",-1]]}',
        b'{"schema":1,"counts":[["lib/source.py","reportArgumentType",true]]}',
    ],
)
def test_corrupt_cache_is_recomputed_and_replaced(
    commands: RatchetCommands, corrupt: bytes
) -> None:
    commands.compare()
    cache_dir = commands.common.parent / ".agent_state/ratchet/cache"
    next(cache_dir.glob("*.json")).write_bytes(corrupt)

    commands.before, commands.after = 2, 3
    repaired = commands.compare()
    assert repaired["pyright_base"] == "computed"
    assert repaired["detectors"] == {
        "pyright": _one_regression("reportArgumentType", 2, 3)
    }

    commands.before = 4
    hot = commands.compare()
    assert hot["pyright_base"] == "cache"
    assert hot["detectors"] == repaired["detectors"]


@pytest.mark.parametrize("first", ["main", "lane"])
def test_worktrees_share_main_checkout_cache(
    commands: RatchetCommands, tmp_path: Path, first: str
) -> None:
    main = commands.root
    lane = tmp_path / "nested/worktrees/lane"
    shutil.copytree(commands.base_tree, lane)
    commands.root = main if first == "main" else lane
    assert commands.compare()["pyright_base"] == "computed"

    commands.root = lane if first == "main" else main
    commands.before, commands.after = 3, 2
    report = commands.compare(base="same-commit-alias")
    assert report["pyright_base"] == "cache"
    assert report["base"] == commands.base
    assert report["detectors"] == {
        "pyright": _one_regression("reportArgumentType", 1, 2)
    }


@pytest.mark.parametrize("configuration_changed", [False, True])
def test_cache_hit_keeps_other_detectors_and_configuration_review(
    commands: RatchetCommands, configuration_changed: bool
) -> None:
    expected_changes: list[dict[str, str]] = []
    if configuration_changed:
        commands.changed += "pyproject.toml\n"
        (commands.root / "pyproject.toml").write_text(
            "[tool.pyright]\ntypeCheckingMode = 'strict'\n", encoding="utf-8"
        )
        expected_changes = [
            {
                "path": "pyproject.toml[tool.pyright].typeCheckingMode",
                "before": "basic",
                "after": "strict",
            }
        ]
    commands.compare()

    report = ratchet.run(commands.root, "HEAD", ("pyright", "ruff"), full_pyright=True)
    assert report["pyright_base"] == "cache"
    assert report["configuration_changes"] == expected_changes
    assert report["detectors"] == {
        "pyright": {"regression_count": 0, "regressions": []},
        "ruff": _one_regression("F401", 1, 2),
    }
    assert report["status"] == "FAIL"


@pytest.mark.parametrize("after, expected", [(0, 0), (2, 1)])
def test_cached_baseline_preserves_main_receipt_and_exit_status(
    commands: RatchetCommands,
    cli_args: list[str],
    capsys: pytest.CaptureFixture[str],
    after: int,
    expected: int,
) -> None:
    assert ratchet.main(cli_args) == 0
    capsys.readouterr()
    commands.after = after

    assert ratchet.main(cli_args) == expected
    report = json.loads(capsys.readouterr().out)
    assert report["pyright_base"] == "cache"
    if expected:
        assert report["status"] == "FAIL"
        assert report["detectors"] == {
            "pyright": _one_regression("reportArgumentType", 1, 2)
        }
    else:
        assert report["status"] == "PASS"
        assert report["detectors"] == {
            "pyright": {"regression_count": 0, "regressions": []}
        }


def test_failed_candidate_on_cache_hit_keeps_tool_error_exit(
    commands: RatchetCommands, cli_args: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert ratchet.main(cli_args) == 0
    capsys.readouterr()
    commands.candidate_failure = True

    assert ratchet.main(cli_args) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "pyright failed" in captured.err
