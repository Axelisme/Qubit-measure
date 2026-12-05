from __future__ import annotations

import io
import json
import subprocess
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import check_ratchet as ratchet
import pytest

pytestmark = pytest.mark.requires_subprocess


@dataclass
class CommandReceipts:
    """External Git/Ruff outputs; the ratchet still parses and compares them."""

    changed: str = "lib/widen.py\n"
    untracked: str = ""
    before_ruff: int = 0
    after_ruff: int = 0


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "lib").mkdir(parents=True)
    (root / "pyproject.toml").write_text(
        '[tool.ruff.lint]\nextend-select = ["PLR0913"]\n\n'
        "[tool.ruff.lint.pylint]\nmax-args = 6\n",
        encoding="utf-8",
    )
    (root / "lib" / "widen.py").write_text(
        "def widen(value: int) -> int:\n    return value + 1\n", encoding="utf-8"
    )
    return root


@pytest.fixture
def command_receipts(
    repository: Path, monkeypatch: pytest.MonkeyPatch
) -> CommandReceipts:
    receipts = CommandReceipts()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name in ("pyproject.toml", "lib/widen.py"):
            archive.add(repository / name, arcname=name)
    base_archive = buffer.getvalue()

    def respond(
        command: tuple[str, ...],
        *,
        cwd: Path,
        stdout: BinaryIO | None = None,
        **_kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        if command[0] == "ruff":
            count = receipts.after_ruff if cwd == repository else receipts.before_ruff
            diagnostics = [
                {"filename": str(cwd / "lib/widen.py"), "code": "PLR0913"}
                for _ in range(count)
            ]
            return subprocess.CompletedProcess(
                command, int(count > 0), json.dumps(diagnostics), ""
            )
        if command == ("git", "archive", "--format=tar", "HEAD"):
            assert stdout is not None
            stdout.write(base_archive)
            return subprocess.CompletedProcess(command, 0, "", "")
        outputs: dict[tuple[str, ...], str] = {
            ("git", "merge-base", "--", "HEAD", "HEAD"): "HEAD\n",
            ("git", "diff", "--name-only", "HEAD"): receipts.changed,
            ("git", "ls-files", "--others", "--exclude-standard"): receipts.untracked,
            (
                "git",
                "diff",
                "--no-ext-diff",
                "--name-status",
                "-z",
                "--find-renames=20%",
                "HEAD",
                "--",
            ): "",
        }
        return subprocess.CompletedProcess(command, 0, outputs[command], "")

    monkeypatch.setattr(ratchet.subprocess, "run", respond)
    return receipts


def git_command(root: Path, *args: str) -> str:
    """Run external Git to construct a real base/candidate comparison."""
    return subprocess.run(
        ("git", *args), cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def radon_repository(tmp_path: Path) -> Path:
    root = tmp_path / "radon-repo"
    root.mkdir()
    (root / "pyproject.toml").write_text("[tool.ruff]\n", encoding="utf-8")
    (root / ".gitignore").write_text(".agent_state/\n", encoding="utf-8")
    git_command(root, "init")
    git_command(root, "config", "user.email", "ratchet@example.test")
    git_command(root, "config", "user.name", "Ratchet test")
    return root


def complexity_source(name: str, complexity: int) -> str:
    """Build a function with CC 1 plus one independent decision per assert."""
    return (
        f"def {name}(value):\n"
        + "".join(f"    assert value != {index}\n" for index in range(complexity - 1))
        + "    return value\n"
    )


def save_radon_base(root: Path, path: str, source: str) -> None:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")
    git_command(root, "add", ".")
    git_command(root, "commit", "-m", "Base source")
    git_command(root, "tag", "base")


@pytest.mark.parametrize("base_ref", ["base", "review-base"])
def test_ratchet_counts_candidate_paths_and_preserves_renamed_baseline(
    radon_repository: Path, base_ref: str
) -> None:
    root = radon_repository
    save_radon_base(root, "lib/old.py", complexity_source("work", 21))
    (root / "lib/shared.py").write_text("VALUE = 1\n", encoding="utf-8")
    (root / "lib/draft.py").write_text("VALUE = 1\n", encoding="utf-8")
    git_command(root, "add", "lib")
    git_command(root, "commit", "-m", "Add shared sources")
    git_command(root, "tag", "-f", "base")
    git_command(root, "branch", "candidate")
    git_command(root, "switch", "-c", "review-base")
    (root / "lib/old.py").write_text(complexity_source("work", 1), encoding="utf-8")
    (root / "lib/shared.py").write_text("VALUE = 2\n", encoding="utf-8")
    (root / "lib/base_only.py").write_text("VALUE = 3\n", encoding="utf-8")
    git_command(root, "add", "lib")
    git_command(root, "commit", "-m", "Advance review base")
    git_command(root, "switch", "candidate")
    git_command(root, "mv", "lib/old.py", "lib/candidate.py")
    git_command(root, "commit", "-m", "Rename candidate source")
    (root / "lib/draft.py").write_text("VALUE = 2\n", encoding="utf-8")
    (root / "lib/untracked.py").write_text("VALUE = 3\n", encoding="utf-8")

    report = ratchet.run(root, base_ref, ["radon"])

    assert report["changed_files"] == [
        "lib/candidate.py",
        "lib/draft.py",
        "lib/untracked.py",
    ]
    assert report["detectors"]["radon"]["regressions"] == []


def test_main_rejects_a_base_without_a_common_ancestor(
    radon_repository: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = radon_repository
    save_radon_base(root, "lib/source.py", "VALUE = 1\n")
    unrelated = git_command(root, "commit-tree", "HEAD^{tree}", "-m", "Other root")
    git_command(root, "branch", "unrelated", unrelated)
    # The CLI finds its checkout from its script path; it has no --root option.
    monkeypatch.setattr(ratchet, "__file__", str(root / "tools" / "check_ratchet.py"))

    assert ratchet.main(["--base", "unrelated", "--detector", "radon"]) == 2
    assert "unrelated has no common ancestor with HEAD" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("before_cc", "after_cc", "expected"),
    [
        (None, 21, True),
        (20, 21, True),
        (21, 40, False),
        (40, 21, False),
        (21, 20, False),
    ],
)
def test_radon_reports_only_new_threshold_crossings(
    radon_repository: Path, before_cc: int | None, after_cc: int, expected: bool
) -> None:
    path = "lib/module.py"
    save_radon_base(
        radon_repository,
        path,
        complexity_source("work", before_cc) if before_cc else "",
    )
    (radon_repository / path).write_text(
        complexity_source("work", after_cc), encoding="utf-8"
    )

    report = ratchet.run(radon_repository, "base", ["radon"])

    assert report["status"] == ("FAIL" if expected else "PASS")
    assert report["detectors"]["radon"]["regressions"] == (
        [{"path": path, "rule": "cyclomatic-complexity", "before": 0, "after": 1}]
        if expected
        else []
    )


def test_radon_drops_a_function_at_twenty_from_the_violation_count(
    radon_repository: Path,
) -> None:
    path = "lib/module.py"
    save_radon_base(radon_repository, path, complexity_source("existing", 21))
    (radon_repository / path).write_text(
        complexity_source("existing", 20)
        + complexity_source("added_one", 21)
        + complexity_source("added_two", 21),
        encoding="utf-8",
    )

    report = ratchet.run(radon_repository, "base", ["radon"])

    assert report["status"] == "FAIL"
    assert report["detectors"]["radon"]["regressions"] == [
        {"path": path, "rule": "cyclomatic-complexity", "before": 1, "after": 2}
    ]


def test_radon_preserves_counts_when_git_recognizes_a_rename(
    radon_repository: Path,
) -> None:
    save_radon_base(radon_repository, "lib/old.py", complexity_source("work", 21))
    git_command(radon_repository, "mv", "lib/old.py", "lib/new.py")

    report = ratchet.run(radon_repository, "base", ["radon"])

    assert report["status"] == "PASS"
    assert report["detectors"]["radon"]["regressions"] == []


@pytest.mark.parametrize(
    ("path", "counted"),
    [
        ("lib/zcu_tools/gui/module.py", True),
        ("zcu_lab/module.py", True),
        ("zcu_lab/v2/module.py", True),
        ("zcu_lab/recipes/module.py", True),
        ("zcu_lab/workflows/module.py", True),
        ("tools/module.py", False),
        ("tests/module.py", False),
        ("scripts/module.py", False),
    ],
)
def test_radon_counts_framework_and_all_user_package_sources(
    radon_repository: Path, path: str, counted: bool
) -> None:
    save_radon_base(radon_repository, path, "")
    (radon_repository / path).write_text(
        complexity_source("work", 21), encoding="utf-8"
    )

    report = ratchet.run(radon_repository, "base", ["radon"])

    assert report["status"] == ("FAIL" if counted else "PASS")
    assert report["detectors"]["radon"]["regressions"] == (
        [{"path": path, "rule": "cyclomatic-complexity", "before": 0, "after": 1}]
        if counted
        else []
    )


def test_a_count_that_rises_is_a_regression() -> None:
    found = ratchet.regressions({("a.py", "C901"): 1}, {("a.py", "C901"): 2})

    assert [(item.path, item.before, item.after) for item in found] == [("a.py", 1, 2)]


def test_an_unchanged_or_falling_count_is_not_a_regression() -> None:
    before = {("a.py", "C901"): 2, ("b.py", "C901"): 3}
    after = {("a.py", "C901"): 2, ("b.py", "C901"): 1}

    assert ratchet.regressions(before, after) == ()


def test_a_rule_absent_from_the_base_counts_from_zero() -> None:
    found = ratchet.regressions({}, {("new.py", "ERA001"): 1})

    assert found[0].before == 0
    assert found[0].increase == 1


def test_regressions_are_ordered_by_size_of_increase() -> None:
    after = {("a.py", "R"): 2, ("b.py", "R"): 9, ("c.py", "R"): 5}

    found = ratchet.regressions({}, after)

    assert [item.path for item in found] == ["b.py", "c.py", "a.py"]


@pytest.mark.parametrize(
    ("before_lines", "after_lines", "expected_increase"),
    [
        (1135, 1137, False),
        (1135, 1001, False),
        (998, 1003, True),
        (1000, 1000, False),
        (1000, 1001, True),
        (None, 1001, True),
        (None, 1000, False),
        (1001, 1000, False),
        (1001, None, False),
    ],
)
def test_file_size_regressions_depend_on_crossing_the_limit(
    tmp_path: Path,
    before_lines: int | None,
    after_lines: int | None,
    expected_increase: bool,
) -> None:
    base = tmp_path / "base"
    candidate = tmp_path / "candidate"
    path = "lib/module.py"
    for tree, lines in ((base, before_lines), (candidate, after_lines)):
        (tree / "lib").mkdir(parents=True)
        if lines is not None:
            (tree / path).write_text("pass\n" * lines, encoding="utf-8")

    before = ratchet.file_size_counts(base, [path])
    after = ratchet.file_size_counts(candidate, [path])

    assert before == (
        {(path, "lines"): 1} if before_lines and before_lines > 1000 else {}
    )
    assert after == ({(path, "lines"): 1} if after_lines and after_lines > 1000 else {})
    found = ratchet.regressions(before, after)
    assert [(item.path, item.rule, item.before, item.after) for item in found] == (
        [(path, "lines", 0, 1)] if expected_increase else []
    )


def test_removing_an_oversize_file_does_not_offset_a_new_one(tmp_path: Path) -> None:
    base = tmp_path / "base"
    candidate = tmp_path / "candidate"
    for tree, name in ((base, "old"), (candidate, "new")):
        (tree / "lib").mkdir(parents=True)
        (tree / "lib" / f"{name}.py").write_text("pass\n" * 1001, encoding="utf-8")
    paths = ["lib/old.py", "lib/new.py"]

    found = ratchet.regressions(
        ratchet.file_size_counts(base, paths),
        ratchet.file_size_counts(candidate, paths),
    )

    assert [(item.path, item.before, item.after) for item in found] == [
        ("lib/new.py", 0, 1)
    ]


def test_changed_files_cover_the_working_tree_not_only_commits(
    repository: Path, command_receipts: CommandReceipts
) -> None:
    command_receipts.untracked = "lib/untracked.py\n"

    found = ratchet.changed_python_files(repository, "HEAD")

    assert found == ("lib/untracked.py", "lib/widen.py")


def test_files_outside_the_checked_roots_are_ignored(
    repository: Path, command_receipts: CommandReceipts
) -> None:
    command_receipts.changed = "docs/note.py\nlib/notes.md\n"

    assert ratchet.changed_python_files(repository, "HEAD") == ()


def test_the_base_tree_is_measured_with_the_candidate_configuration(
    repository: Path, command_receipts: CommandReceipts
) -> None:
    """Enabling a rule must not make its existing findings look new."""
    (repository / "pyproject.toml").write_text("[tool.ruff]\n", encoding="utf-8")
    destination = repository.parent / "scratch"
    destination.mkdir()

    ratchet.extract_base_tree(repository, "HEAD", destination)

    extracted = (destination / "tree" / "pyproject.toml").read_text(encoding="utf-8")
    assert extracted == "[tool.ruff]\n"


def test_adding_a_violation_fails_and_names_the_rule(
    repository: Path, command_receipts: CommandReceipts
) -> None:
    command_receipts.after_ruff = 1

    report = ratchet.run(repository, "HEAD", ["ruff"])

    assert report["status"] == "FAIL"
    assert report["detectors"]["ruff"]["regressions"] == [
        {"path": "lib/widen.py", "rule": "PLR0913", "before": 0, "after": 1}
    ]


def test_a_change_that_adds_no_violation_passes(
    repository: Path, command_receipts: CommandReceipts
) -> None:
    report = ratchet.run(repository, "HEAD", ["ruff"])

    assert report["status"] == "PASS"


def test_removing_a_violation_passes(
    repository: Path, command_receipts: CommandReceipts
) -> None:
    command_receipts.before_ruff = 1

    report = ratchet.run(repository, "HEAD", ["ruff"])

    assert report["status"] == "PASS"


def test_the_base_tree_keeps_its_own_configuration_alongside(
    repository: Path, command_receipts: CommandReceipts
) -> None:
    """Substituting the candidate's config must not hide a new per-file-ignore."""
    original = (repository / "pyproject.toml").read_text(encoding="utf-8")
    (repository / "pyproject.toml").write_text("[tool.ruff]\n", encoding="utf-8")
    destination = repository.parent / "scratch"
    destination.mkdir()

    ratchet.extract_base_tree(repository, "HEAD", destination)

    tree = destination / "tree"
    assert (tree / "pyproject.toml").read_text(encoding="utf-8") == "[tool.ruff]\n"
    assert (tree / "pyproject.base.toml").read_text(encoding="utf-8") == original


def test_widening_a_per_file_ignore_is_a_regression(
    repository: Path, command_receipts: CommandReceipts
) -> None:
    command_receipts.changed = "pyproject.toml\nlib/widen.py\n"
    (repository / "pyproject.toml").write_text(
        '[tool.ruff.lint]\nextend-select = ["PLR0913"]\n\n'
        "[tool.ruff.lint.pylint]\nmax-args = 6\n\n"
        "[tool.ruff.lint.per-file-ignores]\n"
        '"lib/**" = ["PLR0913", "C901"]\n',
        encoding="utf-8",
    )

    report = ratchet.run(repository, "HEAD", ["suppressions"])

    assert report["status"] == "FAIL"
    regressions = report["detectors"]["suppressions"]["regressions"]
    assert regressions[0]["rule"] == "suppression:ruff-per-file-ignore"
    assert regressions[0]["before"] == 0
    assert regressions[0]["after"] == 2


@pytest.mark.parametrize(
    ("candidate", "expected"),
    [
        pytest.param(
            '[tool.ruff.lint]\nignore = ["E501"]\nextend-select = ["C901"]\n',
            [
                {
                    "path": "pyproject.toml[tool.ruff].lint.extend-select",
                    "before": ["PLR0913"],
                    "after": ["C901"],
                },
                {
                    "path": "pyproject.toml[tool.ruff].lint.ignore",
                    "before": None,
                    "after": ["E501"],
                },
                {
                    "path": "pyproject.toml[tool.ruff].lint.pylint.max-args",
                    "before": 6,
                    "after": None,
                },
            ],
            id="added-removed-and-changed-settings-in-path-order",
        ),
        pytest.param(
            "[tool.ruff.lint.pylint]\nmax-args = 6\n\n"
            '[tool.ruff.lint]\nextend-select = ["PLR0913"]\n',
            [],
            id="unchanged-settings-despite-table-order",
        ),
    ],
)
def test_configuration_report_compares_flattened_values_in_path_order(
    repository: Path,
    command_receipts: CommandReceipts,
    candidate: str,
    expected: list[dict[str, object]],
) -> None:
    command_receipts.changed = "pyproject.toml\n"
    (repository / "pyproject.toml").write_text(candidate, encoding="utf-8")

    report = ratchet.run(repository, "HEAD", ["ruff"])

    assert report["configuration_changes"] == expected


def test_a_candidate_that_changes_only_configuration_is_still_judged(
    repository: Path, command_receipts: CommandReceipts
) -> None:
    """No Python file changes, so the detectors must not be skipped."""
    command_receipts.changed = "pyproject.toml\n"
    (repository / "pyproject.toml").write_text(
        '[tool.ruff.lint]\nignore = ["E402", "E501"]\n', encoding="utf-8"
    )

    report = ratchet.run(repository, "HEAD", ["suppressions"])

    assert report["changed_files"] == []
    assert report["status"] == "FAIL"
