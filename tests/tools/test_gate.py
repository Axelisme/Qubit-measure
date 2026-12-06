from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import _support
import gate
import pytest


@pytest.mark.parametrize(
    ("budget_exit", "budget_stdout", "budget_stderr", "gate_exit", "mark", "detail"),
    [
        (0, '{"overage_count": 0}', "", 0, "ok  ", ""),
        (
            1,
            json.dumps(
                {
                    "overage_count": 1,
                    "overages": [
                        {"item": "instructions", "length": 2001, "limit": 2000}
                    ],
                }
            ),
            "instructions: 2001 characters (limit 2000)",
            1,
            "FAIL",
            "instructions",
        ),
        (2, "", "MCP stdio timed out", 1, "FAIL", "MCP stdio timed out"),
    ],
    ids=["within-budget", "over-budget", "checker-error"],
)
def test_main_rejects_a_failed_mcp_budget_check(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    budget_exit: int,
    budget_stdout: str,
    budget_stderr: str,
    gate_exit: int,
    mark: str,
    detail: str,
) -> None:
    """The gate owns exit semantics; the external checker owns the measurement."""

    def external_tool(
        command: tuple[str, ...], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        if any(Path(part).name == "check_mcp_text_budget.py" for part in command):
            return subprocess.CompletedProcess(
                command, budget_exit, budget_stdout, budget_stderr
            )
        stdout = ""
        if command[:2] == ("git", "rev-parse"):
            stdout = "abcdef1234\n"
        elif command[0] != "git":
            stdout = "{}"
        return subprocess.CompletedProcess(command, 0, stdout, "")

    # main cannot accept a synthetic budget checker result through its public interface.
    monkeypatch.setattr(subprocess, "run", external_tool)

    assert gate.main(["--base", "abcdef1234", "--no-fix"]) == gate_exit
    output = capsys.readouterr()
    assert f"{mark} mcp text budget" in output.out
    if detail:
        assert detail in output.out


@pytest.mark.parametrize("overage_count", [0, 2])
def test_main_status_reports_mcp_budget_overages_without_a_base(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    overage_count: int,
) -> None:
    def external_tool(
        command: tuple[str, ...], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        if any(Path(part).name == "check_mcp_text_budget.py" for part in command):
            return subprocess.CompletedProcess(
                command,
                int(overage_count > 0),
                json.dumps({"overage_count": overage_count}),
                "",
            )
        return subprocess.CompletedProcess(command, 0, "[]", "")

    # Status mode has no public way to supply a synthetic budget measurement.
    monkeypatch.setattr(subprocess, "run", external_tool)

    assert gate.main([]) == 0
    output = capsys.readouterr().out
    reading = next(
        line for line in output.splitlines() if line.startswith("mcp text budget")
    )
    assert reading.split()[-1] == str(overage_count)


_REGISTRY_CLEAN = (0, '{"violation_count": 0}', "")
_REGISTRY_WARNING = (0, '{"violation_count": 1}', "warning: bad key\n")
_REGISTRY_ERROR = (1, "", "Lab registration failed\n")
_COMPARE = ["--base", "abcdef1234", "--no-fix"]


@pytest.mark.parametrize(
    ("argv", "registry_receipt", "ratchet_exit", "gate_exit", "registry_row"),
    [
        pytest.param(
            _COMPARE, _REGISTRY_CLEAN, 0, 0, "ok registry key paths", id="clean"
        ),
        pytest.param(
            _COMPARE, _REGISTRY_WARNING, 0, 0, "WARN registry key paths", id="warning"
        ),
        pytest.param(
            _COMPARE,
            _REGISTRY_ERROR,
            0,
            1,
            "FAIL registry key paths",
            id="registration-failure",
        ),
        pytest.param(
            _COMPARE,
            _REGISTRY_WARNING,
            1,
            1,
            "WARN registry key paths",
            id="ratchet-failure-with-warning",
        ),
        pytest.param(
            [],
            _REGISTRY_WARNING,
            0,
            0,
            "registry key paths 1",
            id="status-warning-count",
        ),
        pytest.param(
            [],
            _REGISTRY_ERROR,
            0,
            0,
            "registry key paths unreadable",
            id="status-missing-receipt",
        ),
    ],
)
def test_main_reports_registry_key_paths_without_hiding_gate_failures(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    registry_receipt: tuple[int, str, str],
    ratchet_exit: int,
    gate_exit: int,
    registry_row: str,
) -> None:
    def external_tool(
        command: tuple[str, ...], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        if any(Path(part).name == "check_registry_key_paths.py" for part in command):
            return subprocess.CompletedProcess(command, *registry_receipt)
        if any(Path(part).name == "check_ratchet.py" for part in command):
            return subprocess.CompletedProcess(command, ratchet_exit, "{}", "")
        if command[:2] == ("git", "rev-parse"):
            return subprocess.CompletedProcess(command, 0, "abcdef1234\n", "")
        return subprocess.CompletedProcess(
            command, 0, "" if command[0] == "git" else "{}", "other step stderr"
        )

    # main has no process-runner injection; replace external tool results only.
    monkeypatch.setattr(subprocess, "run", external_tool)

    assert gate.main(argv) == gate_exit
    output = capsys.readouterr().out
    assert registry_row in [" ".join(row.split()) for row in output.splitlines()]
    assert "other step stderr" not in output
    detail = registry_receipt[2].strip()
    if argv:
        assert ("FAIL ratchet" if ratchet_exit else "ok   ratchet") in output
        if detail:
            assert detail in output
    else:
        assert detail not in output
        assert "not a verdict" in output


@pytest.mark.parametrize(("argv", "expected"), [([], 0), (_COMPARE, 1)])
def test_main_reports_example_violations_and_rejects_them_in_compare_mode(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    expected: int,
) -> None:
    def external_tool(
        command: tuple[str, ...], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        if any(Path(part).name == "check_doc_examples.py" for part in command):
            return subprocess.CompletedProcess(
                command, 1, '{"violation_count": 1}', "docs/guide.md:2: Python syntax"
            )
        stdout = ""
        if command[:2] == ("git", "rev-parse"):
            stdout = "abcdef1234\n"
        elif command[0] != "git":
            stdout = "{}"
        return subprocess.CompletedProcess(command, 0, stdout, "")

    # main does not inject subprocess results; substitute only the external boundary.
    monkeypatch.setattr(subprocess, "run", external_tool)

    assert gate.main(argv) == expected
    rows = [" ".join(row.split()) for row in capsys.readouterr().out.splitlines()]
    assert ("FAIL doc examples" if argv else "doc examples 1") in rows


def test_status_runs_a_shared_command_once_and_reads_each_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    command = ("external-quality-check", "all")
    checks = (
        gate.Check("file size", command, "file-size.violation_count"),
        gate.Check("suppressions", command, "suppressions.total"),
    )
    calls: list[tuple[str, ...]] = []

    def external_tool(
        argv: tuple[str, ...], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        return subprocess.CompletedProcess(
            argv,
            1,
            '{"file-size": {"violation_count": 2}, "suppressions": {"total": 7}}',
            "diagnostics",
        )

    # status has no check-list injection; substitute its external-command plan.
    monkeypatch.setattr(gate, "STATUS_CHECKS", checks)
    # status does not expose subprocess calls needed to count invocations.
    monkeypatch.setattr(subprocess, "run", external_tool)

    assert gate.status(tmp_path, with_pyright=False) == {
        "file size": "2",
        "suppressions": "7",
    }
    assert calls == [command]


@pytest.mark.parametrize(
    ("checker", "name", "diagnostic"),
    [
        ("check_doc_readers.py", "doc readers", "guide.md: missing reader declaration"),
        ("doc_relations.py", "markdown links", "guide.md:8: broken anchor"),
    ],
)
def test_main_rejects_a_failed_document_check(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    checker: str,
    name: str,
    diagnostic: str,
) -> None:
    def external_tool(
        command: tuple[str, ...], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        invokes_checker = any(Path(part).name == checker for part in command)
        if invokes_checker and (checker != "doc_relations.py" or "--check" in command):
            return subprocess.CompletedProcess(command, 1, diagnostic, "")
        if command[:2] == ("git", "rev-parse"):
            return subprocess.CompletedProcess(command, 0, "abcdef1234\n", "")
        return subprocess.CompletedProcess(command, 0, "", "")

    # main has no public way to supply a failing document check and its diagnostic.
    monkeypatch.setattr(subprocess, "run", external_tool)

    assert gate.main(_COMPARE) == 1
    output = capsys.readouterr().out
    assert f"FAIL {name}" in output
    assert diagnostic in output


def test_formatting_runs_before_anything_measures_the_code() -> None:
    """Measuring first would report a state the formatter is about to replace."""
    names = [step.name for step in gate.steps("abc", ("lib/a.py",), fix=True)]

    assert names == [
        "ruff import sort",
        "ruff format",
        "import contracts",
        "script awaits",
        "mcp text budget",
        "registry key paths",
        "doc readers",
        "markdown links",
        "doc examples",
        "ratchet",
    ]


def test_the_ratchet_runs_even_when_no_python_file_changed() -> None:
    """A candidate can widen a per-file-ignore without touching any Python."""
    names = [step.name for step in gate.steps("abc", (), fix=True)]

    assert names == [
        "import contracts",
        "script awaits",
        "mcp text budget",
        "registry key paths",
        "doc readers",
        "markdown links",
        "doc examples",
        "ratchet",
    ]


def test_the_rewriting_steps_receive_only_the_changed_files() -> None:
    found = gate.steps("abc", ("lib/a.py", "tests/b.py"), fix=True)

    assert found[0].command[-2:] == ("lib/a.py", "tests/b.py")
    assert found[1].command[-2:] == ("lib/a.py", "tests/b.py")


def test_deleted_files_are_not_handed_to_the_rewriters(tmp_path: Path) -> None:
    """A retirement candidate deletes files; ruff fails on a path that is gone."""
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "kept.py").write_text("x = 1\n")

    assert gate.present(tmp_path, ("lib/gone.py", "lib/kept.py")) == ("lib/kept.py",)


def test_the_ratchet_is_given_the_resolved_base() -> None:
    ratchet = next(
        step for step in gate.steps("deadbeef", (), fix=True) if step.name == "ratchet"
    )

    assert ratchet.command[-2:] == ("--base", "deadbeef")


class _StubRatchet:
    """Stands in for the loaded check_ratchet tool: a fixed base, one changed file."""

    class RatchetError(Exception):
        pass

    @staticmethod
    def resolve_base(_root: Path, base: str) -> str:
        return base

    @staticmethod
    def changed_python_files(_root: Path, _base: str) -> tuple[str, ...]:
        return ()


def _run_gate_with_ratchet_outcome(
    monkeypatch: pytest.MonkeyPatch, ratchet: gate.Outcome
) -> tuple[int, list[str]]:
    # main does not accept a synthetic ratchet base or changed-file list.
    monkeypatch.setattr(_support, "load_tool", lambda _name: _StubRatchet)

    def fake_run_step(step: gate.Step, _root: Path) -> gate.Outcome:
        if step.name == "ratchet":
            return ratchet
        return gate.Outcome(step.name, step.command, 0, "", "")

    # main has no public input for a failed ratchet receipt.
    monkeypatch.setattr(gate, "run_step", fake_run_step)
    lines: list[str] = []
    monkeypatch.setattr(
        "builtins.print", lambda *a, **_k: lines.append(" ".join(map(str, a)))
    )
    code = gate.main(["--base", "abcdef1234", "--no-fix"])
    return code, lines


def test_a_failing_ratchet_names_the_rule_that_rose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outcome = gate.Outcome(
        name="ratchet",
        command=("x",),
        returncode=1,
        stdout=(
            '{"base": "abcdef1234", "changed_files": ["lib/a.py"], "detectors": '
            '{"ruff": {"regression_count": 1, "regressions": [{"after": 2, '
            '"before": 1, "path": "lib/a.py", "rule": "C901"}]}}, "status": "FAIL"}'
        ),
        stderr="",
    )

    code, output = _run_gate_with_ratchet_outcome(monkeypatch, outcome)

    assert code == 1
    assert "FAIL ratchet" in output
    joined = "\n".join(output)
    assert "lib/a.py C901 1 -> 2" in joined
    assert "1 changed Python file(s)" in joined


def test_an_unreadable_ratchet_report_falls_back_to_its_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outcome = gate.Outcome(
        name="ratchet",
        command=("x",),
        returncode=2,
        stdout="",
        stderr="ratchet failed: git merge-base failed\n",
    )

    code, output = _run_gate_with_ratchet_outcome(monkeypatch, outcome)

    assert code == 1
    assert output.index("FAIL ratchet") + 1 == output.index(
        "ratchet failed: git merge-base failed"
    )


@pytest.mark.parametrize(
    ("stdout", "returncode", "count_key", "expected"),
    [
        ('{"violation_count": 19}', 0, "violation_count", "19"),
        ('{"summary": {"errorCount": 3620}}', 1, "summary.errorCount", "3620"),
        ("[1, 2, 3]", 1, "__len__", "3"),
        ("", 0, None, "green"),
        ("", 1, None, "RED"),
        ("not json", 0, "total", "unreadable"),
    ],
    ids=["named-key", "nested-key", "list-length", "success", "failure", "unreadable"],
)
def test_measure_reports_external_receipts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stdout: str,
    returncode: int,
    count_key: str | None,
    expected: str,
) -> None:
    check = gate.Check("probe", ("external-check",), count_key)
    receipt = subprocess.CompletedProcess(check.command, returncode, stdout, "")
    # measure does not accept a completed process with a synthetic receipt.
    monkeypatch.setattr(gate.subprocess, "run", Mock(return_value=receipt))

    assert gate.measure(check, tmp_path) == expected
