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
    base_pyright_errors: int = 1
    candidate_pyright_errors: int = 1
    base_pyright_stderr: str = ""
    candidate_pyright_stderr: str = ""
    candidate_unchanged_pyright_error: bool = False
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
                return self._pyright_report(command, cwd)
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
            case ("git", "ls-files", *_):
                pass  # No untracked files.
            case ("ruff", "check", *_):
                output = json.dumps(
                    [{"filename": str(cwd / "lib/source.py"), "code": "F401"}]
                    * (2 if candidate else 1)
                )
                code = 1
            case _:
                raise AssertionError(f"Unexpected command: {command}")
        return subprocess.CompletedProcess(command, code, output, "")

    def _pyright_report(
        self, command: tuple[str, ...], cwd: Path
    ) -> subprocess.CompletedProcess[str]:
        candidate = cwd == self.root
        stderr = (
            self.candidate_pyright_stderr if candidate else self.base_pyright_stderr
        )
        if stderr:
            return subprocess.CompletedProcess(command, 2, "", stderr)

        selected_files = {cwd / arg for arg in command if arg.endswith(".py")}
        source = cwd / "lib/source.py"
        source_selected = not selected_files or source in selected_files
        count = self.candidate_pyright_errors if candidate else self.base_pyright_errors
        diagnostics = [
            {"file": str(source), "severity": "error", "rule": "reportArgumentType"}
            for _ in range(count if source_selected else 0)
        ]
        unchanged = cwd / "lib/unchanged.py"
        if (
            candidate
            and self.candidate_unchanged_pyright_error
            and (not selected_files or unchanged in selected_files)
        ):
            diagnostics.append(
                {
                    "file": str(unchanged),
                    "severity": "error",
                    "rule": "reportReturnType",
                }
            )
        code = int(bool(diagnostics))
        if source_selected:
            diagnostics.append({"file": str(source), "severity": "warning"})
        return subprocess.CompletedProcess(
            command, code, json.dumps({"generalDiagnostics": diagnostics}), ""
        )

    def compare_full_pyright(self, *, base: str = "HEAD") -> dict[str, object]:
        """Compare whole-tree reports through the public ratchet interface."""
        return ratchet.run(self.root, base, ("pyright",), full_pyright=True)


@pytest.fixture
def commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RatchetCommands:
    base_tree = tmp_path / "base"
    (base_tree / "lib").mkdir(parents=True)
    (base_tree / "lib/source.py").write_text("value = 1\n", encoding="utf-8")
    (base_tree / "lib/unchanged.py").write_text(
        "from lib.source import value\n", encoding="utf-8"
    )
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


def _set_strict_pyright_mode(root: Path) -> None:
    (root / "pyproject.toml").write_text(
        "[tool.pyright]\ntypeCheckingMode = 'strict'\n", encoding="utf-8"
    )


def test_full_comparison_reuses_counts_but_always_checks_candidate(
    commands: RatchetCommands,
) -> None:
    cold = commands.compare_full_pyright()
    assert cold["base"] == commands.base
    assert cold["changed_files"] == ["lib/source.py"]
    assert cold["pyright_scope"] == "full"
    assert cold["pyright_base"] == "computed"
    assert cold["configuration_changes"] == []
    assert cold["detectors"] == {"pyright": {"regression_count": 0, "regressions": []}}
    assert cold["status"] == "PASS"

    commands.base_pyright_stderr = "synthetic baseline Pyright failure"
    commands.candidate_pyright_errors = 2
    hot = commands.compare_full_pyright()
    assert hot["pyright_base"] == "cache"
    assert hot["status"] == "FAIL"
    assert hot["detectors"] == {"pyright": _one_regression("reportArgumentType", 1, 2)}


def test_changed_pyright_ignores_unchanged_files_and_full_cache(
    commands: RatchetCommands,
) -> None:
    assert commands.compare_full_pyright()["pyright_base"] == "computed"
    commands.candidate_unchanged_pyright_error = True
    for base_errors, candidate_errors in ((3, 4), (4, 5)):
        commands.base_pyright_errors = base_errors
        commands.candidate_pyright_errors = candidate_errors
        changed = ratchet.run(commands.root, "HEAD", ("pyright",))
        assert changed["pyright_scope"] == "changed"
        assert changed["detectors"] == {
            "pyright": _one_regression(
                "reportArgumentType", base_errors, candidate_errors
            )
        }


@pytest.mark.parametrize("component", ["base", "config", "lock", "pyright", "python"])
def test_each_cache_key_component_invalidates_the_baseline(
    commands: RatchetCommands, monkeypatch: pytest.MonkeyPatch, component: str
) -> None:
    commands.compare_full_pyright()
    assert commands.compare_full_pyright()["pyright_base"] == "cache"
    if component == "base":
        commands.base = "b" * 40
    elif component == "config":
        _set_strict_pyright_mode(commands.root)
    elif component == "lock":
        (commands.root / "uv.lock").write_text("version = 2\n", encoding="utf-8")
    elif component == "pyright":
        commands.version = "pyright 1.1.412\n"
    else:
        monkeypatch.setattr(platform, "python_version", lambda: "99.0.0")
    commands.base_pyright_errors, commands.candidate_pyright_errors = 2, 3
    changed = commands.compare_full_pyright()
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
        pytest.param(-1, id="negative-count"),
        pytest.param(True, id="boolean-count"),
    ],
)
def test_corrupt_cache_is_recomputed_and_replaced(
    commands: RatchetCommands, corrupt: bytes | int
) -> None:
    commands.compare_full_pyright()
    cache_dir = commands.common.parent / ".agent_state/ratchet/cache"
    entry = next(cache_dir.glob("*.json"))
    if isinstance(corrupt, bytes):
        entry.write_bytes(corrupt)
    else:
        payload = json.loads(entry.read_text(encoding="utf-8"))
        payload["counts"][0][2] = corrupt
        entry.write_text(json.dumps(payload), encoding="utf-8")

    commands.base_pyright_errors, commands.candidate_pyright_errors = 2, 3
    repaired = commands.compare_full_pyright()
    assert repaired["pyright_base"] == "computed"
    assert repaired["detectors"] == {
        "pyright": _one_regression("reportArgumentType", 2, 3)
    }

    commands.base_pyright_errors = 4
    hot = commands.compare_full_pyright()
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
    assert commands.compare_full_pyright()["pyright_base"] == "computed"

    commands.root = lane if first == "main" else main
    commands.base_pyright_errors, commands.candidate_pyright_errors = 3, 2
    report = commands.compare_full_pyright(base="same-commit-alias")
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
        _set_strict_pyright_mode(commands.root)
        expected_changes = [
            {
                "path": "pyproject.toml[tool.pyright].typeCheckingMode",
                "before": "basic",
                "after": "strict",
            }
        ]
    commands.compare_full_pyright()

    report = ratchet.run(commands.root, "HEAD", ("pyright", "ruff"), full_pyright=True)
    assert report["pyright_base"] == "cache"
    assert report["configuration_changes"] == expected_changes
    assert report["detectors"] == {
        "pyright": {"regression_count": 0, "regressions": []},
        "ruff": _one_regression("F401", 1, 2),
    }
    assert report["status"] == "FAIL"


def test_cached_pyright_alone_reports_configuration_changes(
    commands: RatchetCommands,
) -> None:
    commands.changed = "pyproject.toml\n"
    _set_strict_pyright_mode(commands.root)
    assert commands.compare_full_pyright()["pyright_base"] == "computed"

    report = commands.compare_full_pyright()
    assert report["pyright_base"] == "cache"
    assert report["configuration_changes"] == [
        {
            "path": "pyproject.toml[tool.pyright].typeCheckingMode",
            "before": "basic",
            "after": "strict",
        }
    ]
    assert report["status"] == "PASS"


@pytest.mark.parametrize("candidate_errors, expected", [(0, 0), (2, 1)])
def test_cached_baseline_preserves_main_receipt_and_exit_status(
    commands: RatchetCommands,
    cli_args: list[str],
    capsys: pytest.CaptureFixture[str],
    candidate_errors: int,
    expected: int,
) -> None:
    assert ratchet.main(cli_args) == 0
    capsys.readouterr()
    commands.candidate_pyright_errors = candidate_errors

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
    commands.base_pyright_stderr = "synthetic baseline Pyright failure"
    commands.candidate_pyright_stderr = "synthetic candidate Pyright failure"

    assert ratchet.main(cli_args) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "pyright failed" in captured.err
    assert "synthetic candidate Pyright failure" in captured.err
    assert "synthetic baseline Pyright failure" not in captured.err
