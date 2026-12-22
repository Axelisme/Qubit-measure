"""Document-relation behavior through synthetic source mappings and one real Git diff."""

import gzip
import subprocess
from pathlib import Path

import pytest
from doc_relations import (
    Hit,
    Related,
    Term,
    Violation,
    check_references,
    find_hits,
    main,
    related_documents,
    search_terms,
)

pytestmark = pytest.mark.requires_subprocess

_KERNEL = "lib/pkg/engine/kernels/t6.py"
_SOURCES = {
    "lib/pkg/engine/README.md": "Engine notes, governed by ADR-0078.\n",
    "lib/pkg/engine/kernels/README.md": "Kernel notes.\n",
    "lib/pkg/README.md": "Package notes.\n",
    "lib/pkg/sim/README.md": "The simulator borrows the plan, see ADR-0078.\n",
    "lib/pkg/gui/README.md": "GUI notes, see ADR-0067.\n",
    "docs/adr/0078-engine-boundary.md": "# 0078\n",
    "docs/adr/0067-gui.md": "# 0067\n",
    "docs/discussions/2026-01-01-engine.md": "Snapshot citing ADR-0078.\n",
    "docs/adr/retired/0011-old.md": "Retired text citing ADR-0078.\n",
}


def test_related_documents_follow_readme_chain_and_shared_records() -> None:
    found = related_documents([_KERNEL], _SOURCES)

    assert found == (
        Related(
            "docs/adr/0078-engine-boundary.md",
            "ADR-0078 cited by lib/pkg/engine/README.md",
        ),
        Related("lib/pkg/README.md", f"README chain of {_KERNEL}"),
        Related("lib/pkg/engine/README.md", f"README chain of {_KERNEL}"),
        Related("lib/pkg/engine/kernels/README.md", f"README chain of {_KERNEL}"),
        Related("lib/pkg/sim/README.md", "cites ADR-0078"),
    )


def test_related_documents_include_records_cited_by_changed_code() -> None:
    sources = {**_SOURCES, "lib/pkg/gui/view.py": "# layout rule: ADR-0067\n"}

    found = related_documents(["lib/pkg/gui/view.py"], sources)

    assert (
        Related("docs/adr/0067-gui.md", "ADR-0067 cited by lib/pkg/gui/README.md")
        in found
    )


def test_related_documents_list_a_widely_cited_record_without_its_citers() -> None:
    sources = {
        "lib/pkg/README.md": "Placement follows ADR-0072.\n",
        "docs/adr/0072-boundaries.md": "# 0072\n",
        **{f"lib/other{n}/README.md": "See ADR-0072.\n" for n in range(9)},
    }

    found = related_documents(["lib/pkg/mod.py"], sources)

    assert found == (
        Related(
            "docs/adr/0072-boundaries.md",
            "ADR-0072 cited by lib/pkg/README.md; its 9 other citers are not listed",
        ),
        Related("lib/pkg/README.md", "README chain of lib/pkg/mod.py"),
    )


def test_search_terms_name_removed_and_changed_public_definitions() -> None:
    before = {
        _KERNEL: "LIMIT = 3\n\ndef advance(x):\n    return x\n\ndef gone():\n    pass\n\n"
        "class Plan:\n    def close(self):\n        return 1\n\ndef _private():\n    pass\n"
    }
    after = {
        _KERNEL: "LIMIT = 4\n\ndef advance(x):\n    return x\n\n"
        "class Plan:\n    def close(self):\n        return 2\n\ndef _private():\n    return 1\n"
    }

    assert search_terms(before, after) == (
        Term("LIMIT", "changed name"),
        Term("Plan", "changed name"),
        Term("gone", "removed name"),
        Term("kernels/t6.py", "changed path"),
    )


def test_search_terms_treat_a_deleted_file_as_removed_names() -> None:
    before = {"tools/old.py": "def helper():\n    pass\n"}

    assert search_terms(before, {}) == (
        Term("helper", "removed name"),
        Term("tools/old.py", "changed path"),
    )


def test_find_hits_match_names_as_whole_words_in_live_documents() -> None:
    documents = {
        "lib/pkg/sim/README.md": "The `Plan` owns caches.\nPlanner is unrelated.\n",
        "docs/discussions/2026-01-01-engine.md": "Plan as it was.\n",
        "docs/guide.md": "See [t6](../lib/pkg/engine/kernels/t6.py).\n",
    }
    terms = [Term("Plan", "changed name"), Term("kernels/t6.py", "changed path")]

    assert find_hits(terms, documents) == (
        Hit("Plan", "lib/pkg/sim/README.md", 1, "The `Plan` owns caches."),
        Hit(
            "kernels/t6.py",
            "docs/guide.md",
            1,
            "See [t6](../lib/pkg/engine/kernels/t6.py).",
        ),
    )


def test_check_references_reports_missing_targets_line_anchors_and_records() -> None:
    documents = {
        "lib/pkg/README.md": (
            "[ok](engine/README.md) [gone](engine/missing.md)\n"
            "[pinned](engine/kernels/t6.py#L12) [web](https://example.org) [top](#notes)\n"
            "Governed by ADR-0078 and ADR-0999.\n"
            "[directory](engine/) [section](engine/README.md#notes) "
            "[mail](mailto:reader@example.org)\n"
            "# Notes\n"
        ),
        "lib/pkg/engine/README.md": "# Notes\n",
        "docs/discussions/2026-01-01-engine.md": "[stale](../gone.md) ADR-0999\n",
        "docs/adr/retired/0011-old.md": "[stale](../gone.md) ADR-0999\n",
    }
    tracked = frozenset(
        {*documents, "lib/pkg/engine/kernels/t6.py", "docs/adr/0078-engine-boundary.md"}
    )

    assert check_references(documents, tracked) == (
        Violation(
            "docs/adr/retired/0011-old.md", 1, "link target is not tracked: ../gone.md"
        ),
        Violation(
            "docs/discussions/2026-01-01-engine.md",
            1,
            "link target is not tracked: ../gone.md",
        ),
        Violation(
            "lib/pkg/README.md", 1, "link target is not tracked: engine/missing.md"
        ),
        Violation(
            "lib/pkg/README.md",
            2,
            "link pins a line number: engine/kernels/t6.py#L12",
        ),
        Violation("lib/pkg/README.md", 3, "record does not exist: ADR-0999"),
    )


def test_check_references_reports_line_pins_in_snapshots() -> None:
    snapshot = "docs/discussions/2026-01-01-engine.md"
    documents = {
        snapshot: "[pinned](../../tools/engine.py#L12) [file](../../tools/engine.py)\n",
    }

    assert check_references(documents, frozenset({snapshot, "tools/engine.py"})) == (
        Violation(snapshot, 1, "link pins a line number: ../../tools/engine.py#L12"),
    )


def test_check_references_checks_markdown_fragments_in_prose_and_snapshots() -> None:
    documents = {
        "docs/discussions/review.md": (
            "[valid](../guide.md#usage) [removed](../guide.md#old-usage)\n"
            "[web](https://example.org/guide.md#old-usage)\n"
        ),
        "docs/guide.md": (
            "# Usage\n"
            "~~~markdown\n"
            "# Example\n"
            "[ignored](#removed)\n"
            "~~~\n"
            "[valid](#usage) [missing](#example) [data](data.csv#example)\n"
        ),
    }

    assert check_references(documents, frozenset({*documents, "docs/data.csv"})) == (
        Violation(
            "docs/discussions/review.md",
            1,
            "link anchor does not exist: ../guide.md#old-usage",
        ),
        Violation("docs/guide.md", 6, "link anchor does not exist: #example"),
    )


def test_check_references_uses_rendered_heading_text_for_the_slug() -> None:
    documents = {
        "docs/guide.md": (
            "## **Run** _µs_ [with](https://example.org) `step_A` "
            "<span>Ω</span> — 快速 E\u0301! ##\n"
            "[valid](#run-%C2%B5s-with-step_a-%CF%89--%E5%BF%AB%E9%80%9F-e%CC%81)\n"
            "[invalid](#run-_µs_-with-step_a-ω--快速-e\u0301)\n"
        ),
    }

    assert check_references(documents, frozenset(documents)) == (
        Violation(
            "docs/guide.md",
            3,
            "link anchor does not exist: #run-_µs_-with-step_a-ω--快速-e\u0301",
        ),
    )


def test_check_references_keeps_literal_code_in_heading_slugs() -> None:
    documents = {
        "guide.md": (
            "## _Use_ **[`__init_subclass__`](api.py)** with ``<a> `X` _Y_``\n"
            "[valid](#use-__init_subclass__-with-a-x-_y_)\n"
            "[stripped](#use-init_subclass-with--x-y)\n"
        ),
    }

    assert check_references(documents, frozenset({*documents, "api.py"})) == (
        Violation(
            "guide.md", 3, "link anchor does not exist: #use-init_subclass-with--x-y"
        ),
    )


def test_check_references_assigns_distinct_anchors_to_repeated_headings() -> None:
    documents = {
        "guide.md": (
            "# Quick start\n"
            "## Quick start-1\n"
            "### Quick start\n"
            "### Quick start\n"
            "[first](#quick-start) [second](#quick-start-1) "
            "[third](#quick-start-2) [fourth](#quick-start-3) [missing](#quick-start-4)\n"
        ),
    }

    assert check_references(documents, frozenset(documents)) == (
        Violation("guide.md", 5, "link anchor does not exist: #quick-start-4"),
    )


def test_check_references_accepts_explicit_anchor_ids_and_names() -> None:
    documents = {
        "guide.md": (
            "<a class='section' id=\"Stable-ID\"></a>\n"
            "<a name='named-section'></a>\n"
            "<span id='not-an-anchor'></span>\n"
            "```html\n<a id='only-an-example'></a>\n```\n"
            "[id](#Stable-ID) [name](#named-section) [wrong case](#stable-id)\n"
            "[span](#not-an-anchor) [example](#only-an-example)\n"
        ),
    }

    assert check_references(documents, frozenset(documents)) == (
        Violation("guide.md", 7, "link anchor does not exist: #stable-id"),
        Violation("guide.md", 8, "link anchor does not exist: #not-an-anchor"),
        Violation("guide.md", 8, "link anchor does not exist: #only-an-example"),
    )


def test_check_references_ignores_links_and_explicit_anchors_in_code_spans() -> None:
    documents = {
        "guide.md": (
            "Example: `[sample](missing.md)` and ``<a id='example-id'></a>``.\n"
            "Another example: ``<a name='example-name'></a>\n"
            "[sample](also-missing.md) with a literal `backtick` inside``.\n"
            "[`live`](#real) [`broken`](missing-live.md)\n"
            "<a id='real'></a>\n"
            "[id](#example-id) [name](#example-name)\n"
            "An unmatched `` opener leaves [this](unmatched.md) as a link.\n"
            "\n"
            "This `` pair does not cross a paragraph boundary.\n"
        ),
    }

    assert check_references(documents, frozenset(documents)) == (
        Violation("guide.md", 4, "link target is not tracked: missing-live.md"),
        Violation("guide.md", 6, "link anchor does not exist: #example-id"),
        Violation("guide.md", 6, "link anchor does not exist: #example-name"),
        Violation("guide.md", 7, "link target is not tracked: unmatched.md"),
    )


def test_check_references_skips_fenced_links_but_keeps_prose_lines_and_adrs() -> None:
    documents = {
        "guide.md": (
            "[before](first.md)\n"
            "```markdown\n"
            "[example](missing.md) [pinned](module.py#L12)\n"
            "ADR-0999\n"
            "```\n"
            "[after](last.md)\n"
        )
    }

    assert check_references(documents, frozenset()) == (
        Violation("guide.md", 1, "link target is not tracked: first.md"),
        Violation("guide.md", 4, "record does not exist: ADR-0999"),
        Violation("guide.md", 6, "link target is not tracked: last.md"),
    )


@pytest.mark.parametrize(
    ("opening", "non_closers", "closing"),
    [
        (
            "   ````markdown",
            ("```", "~~~~", "```` trailing", "    ````"),
            " ````` \t",
        ),
        (
            " ~~~markdown `info`",
            ("~~", "```", "~~~ trailing", "    ~~~"),
            "  ~~~~ \t",
        ),
    ],
    ids=["backticks", "tildes"],
)
def test_check_references_requires_a_matching_fence_of_sufficient_length(
    opening: str, non_closers: tuple[str, ...], closing: str
) -> None:
    lines = [opening, "[example](hidden.md)"]
    for line in non_closers:
        lines.extend([line, "[still example](hidden.md)"])
    lines.extend([closing, "[prose](missing.md)"])

    assert check_references({"guide.md": "\n".join(lines)}, frozenset()) == (
        Violation("guide.md", 12, "link target is not tracked: missing.md"),
    )


@pytest.mark.parametrize(
    "opening", ["``markdown", "    ```markdown", "```markdown `info`"]
)
def test_check_references_does_not_treat_invalid_openers_as_fenced_code(
    opening: str,
) -> None:
    documents = {"guide.md": f"{opening}\n[prose](missing.md)\n"}

    assert check_references(documents, frozenset()) == (
        Violation("guide.md", 2, "link target is not tracked: missing.md"),
    )


def test_check_references_ends_unclosed_fences_at_the_document_boundary() -> None:
    documents = {
        "b.md": "[prose](missing.md)\n",
        "a.md": "~~~markdown [info](example.md)\n[example](hidden.md)\n",
    }

    assert check_references(documents, frozenset()) == (
        Violation("b.md", 1, "link target is not tracked: missing.md"),
    )


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.com",
            *args,
        ],
        check=True,
        capture_output=True,
    )


def _commit_base(repo: Path) -> None:
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")


def test_main_lists_related_documents_and_hits_for_a_diff(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "pkg" / "README.md").write_text("Notes.\n", encoding="utf-8")
    (tmp_path / "pkg" / "plan.py").write_text(
        "class Plan:\n    size = 1\n", encoding="utf-8"
    )
    (tmp_path / "docs" / "guide.md").write_text(
        "The `Plan` is small.\n", encoding="utf-8"
    )
    _commit_base(tmp_path)
    (tmp_path / "pkg" / "plan.py").write_text(
        "class Plan:\n    size = 2\n", encoding="utf-8"
    )

    assert main(["HEAD", "--root", str(tmp_path), "--term", "small"]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert "related: pkg/README.md  (README chain of pkg/plan.py)" in lines
    assert "hit: docs/guide.md:1: Plan (changed name): The `Plan` is small." in lines
    assert "hit: docs/guide.md:1: small (given): The `Plan` is small." in lines


@pytest.mark.parametrize("base_ref", ["fork-point", "review-base"])
def test_main_lists_candidate_changes_and_reads_before_text_at_the_fork(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], base_ref: str
) -> None:
    for folder in ("committed", "draft", "untracked", "upstream"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "README.md").write_text("Notes.\n", encoding="utf-8")
    plan = tmp_path / "committed/plan.py"
    draft = tmp_path / "draft/work.py"
    shared = tmp_path / "upstream/shared.py"
    plan.write_text("class Plan:\n    size = 1\n", encoding="utf-8")
    draft.write_text("SIZE = 1\n", encoding="utf-8")
    shared.write_text("UPSTREAM = 1\n", encoding="utf-8")
    (tmp_path / "guide.md").write_text(
        "See `Plan`, `UPSTREAM`, and `upstream/new.py`.\n", encoding="utf-8"
    )
    _commit_base(tmp_path)
    _git(tmp_path, "tag", "fork-point")
    _git(tmp_path, "branch", "candidate")
    _git(tmp_path, "switch", "-c", "review-base")
    plan.write_text("class Plan:\n    size = 2\n", encoding="utf-8")
    shared.write_text("UPSTREAM = 2\n", encoding="utf-8")
    (tmp_path / "upstream/new.py").write_text("NEW = 1\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "Advance review base")
    _git(tmp_path, "switch", "candidate")
    plan.write_text("class Plan:\n    size = 2\n", encoding="utf-8")
    _git(tmp_path, "commit", "-qam", "Update plan")
    draft.write_text("SIZE = 2\n", encoding="utf-8")
    (tmp_path / "untracked/new.py").write_text("NEW = 2\n", encoding="utf-8")

    assert main([base_ref, "--root", str(tmp_path)]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert {line for line in lines if line.startswith("related:")} == {
        "related: committed/README.md  (README chain of committed/plan.py)",
        "related: draft/README.md  (README chain of draft/work.py)",
        "related: untracked/README.md  (README chain of untracked/new.py)",
    }
    assert [line for line in lines if line.startswith("hit:")] == [
        "hit: guide.md:1: Plan (changed name): See `Plan`, `UPSTREAM`, and `upstream/new.py`."
    ]


@pytest.mark.parametrize("planned", ["pkg/plan.py", "pkg", "./pkg/"])
def test_main_lists_what_moving_a_tracked_path_would_touch_without_a_diff(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], planned: str
) -> None:
    for folder in ("pkg", "pkg_other", "docs/adr"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "pkg/README.md").write_text("Owned by ADR-0063.\n", encoding="utf-8")
    (tmp_path / "pkg/plan.py").write_text("class Plan:\n    pass\n", encoding="utf-8")
    (tmp_path / "pkg_other/plan.py").write_text("class Other: ...\n", encoding="utf-8")
    (tmp_path / "docs/adr/0063-owner.md").write_text("# Owner\n", encoding="utf-8")
    (tmp_path / "docs/guide.md").write_text(
        "`Plan` and `Other` differ.\n", encoding="utf-8"
    )
    _commit_base(tmp_path)

    assert main(["--plan", planned, "--root", str(tmp_path), "--term", "differ"]) == 0

    first_moved = "pkg/plan.py" if planned == "pkg/plan.py" else "pkg/README.md"
    assert capsys.readouterr().out.splitlines() == [
        "related: docs/adr/0063-owner.md  (ADR-0063 cited by pkg/README.md)",
        f"related: pkg/README.md  (README chain of {first_moved})",
        "hit: docs/guide.md:1: Plan (removed name): `Plan` and `Other` differ.",
        "hit: docs/guide.md:1: differ (given): `Plan` and `Other` differ.",
    ]


def test_main_plan_finds_links_to_documents_and_images_that_would_move(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg/README.md").write_text("Notes.\n", encoding="utf-8")
    (tmp_path / "pkg/plot.png").write_bytes(b"\x89PNG\xff")
    (tmp_path / "guide.md").write_text(
        "[Notes](pkg/README.md)\n![Plot](pkg/plot.png)\n", encoding="utf-8"
    )
    _commit_base(tmp_path)

    assert main(["--plan", "pkg", "--root", str(tmp_path)]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert [line for line in lines if line.startswith("hit:")] == [
        "hit: guide.md:1: pkg/README.md (changed path): [Notes](pkg/README.md)",
        "hit: guide.md:2: pkg/plot.png (changed path): ![Plot](pkg/plot.png)",
    ]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--plan", "pkg/plan.py", "pkg/typo.py"], "pkg/typo.py"),
        (["HEAD", "--plan", "pkg/plan.py"], "--plan"),
        (["--check", "--plan", "pkg/plan.py"], "--plan"),
    ],
)
def test_main_rejects_untracked_plan_paths_and_mixed_modes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
    message: str,
) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg/plan.py").write_text("SIZE = 1\n", encoding="utf-8")
    _commit_base(tmp_path)

    with pytest.raises(SystemExit) as error:
        main([*arguments, "--root", str(tmp_path)])

    assert error.value.code == 2
    assert message in capsys.readouterr().err


def test_main_rejects_a_base_without_a_common_ancestor(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "guide.md").write_text("Notes.\n", encoding="utf-8")
    _commit_base(tmp_path)
    _git(tmp_path, "branch", "candidate")
    _git(tmp_path, "switch", "--orphan", "unrelated")
    _git(tmp_path, "commit", "--allow-empty", "-qm", "Other root")
    _git(tmp_path, "switch", "candidate")

    with pytest.raises(SystemExit) as error:
        main(["unrelated", "--root", str(tmp_path)])

    assert error.value.code == 2
    assert "unrelated has no common ancestor with HEAD" in capsys.readouterr().err


def test_main_keeps_binary_changed_paths_in_the_readme_chain(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "README.md").write_text("Notes.\n", encoding="utf-8")
    _commit_base(tmp_path)
    (tmp_path / "pkg" / "scene.json.gz").write_bytes(
        gzip.compress(b'{"value": 1}\n', mtime=0)
    )
    _git(tmp_path, "add", "-A")

    assert main(["HEAD", "--root", str(tmp_path)]) == 0

    assert (
        "related: pkg/README.md  (README chain of pkg/scene.json.gz)"
        in capsys.readouterr().out.splitlines()
    )


def test_main_reads_adr_citations_from_changed_utf8_data(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "docs" / "adr").mkdir(parents=True)
    (tmp_path / "docs" / "adr" / "0001-data.md").write_text(
        "# Data\n", encoding="utf-8"
    )
    (tmp_path / "scene.data").write_text("old\n", encoding="utf-8")
    _commit_base(tmp_path)
    (tmp_path / "scene.data").write_text("ADR-0001\n", encoding="utf-8")

    assert main(["HEAD", "--root", str(tmp_path)]) == 0

    assert (
        "related: docs/adr/0001-data.md  (ADR-0001 cited by scene.data)"
        in capsys.readouterr().out.splitlines()
    )


@pytest.mark.parametrize(
    ("filename", "mode"),
    [("notes.md", "HEAD"), ("code.py", "HEAD"), ("notes.md", "--check")],
)
def test_main_rejects_non_utf8_markdown_and_python(
    tmp_path: Path, filename: str, mode: str
) -> None:
    source = tmp_path / filename
    source.write_text("", encoding="utf-8")
    _commit_base(tmp_path)
    source.write_bytes(b"\xff")

    with pytest.raises(UnicodeDecodeError):
        main([mode, "--root", str(tmp_path)])


def test_main_replaces_the_hits_of_a_term_over_the_limit_with_a_count(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "notes.md").write_text("alpha\nalpha\nalpha\n", encoding="utf-8")
    (tmp_path / "a.py").write_text("X = 1\n", encoding="utf-8")
    _commit_base(tmp_path)

    assert (
        main(["HEAD", "--root", str(tmp_path), "--term", "alpha", "--max-hits", "2"])
        == 0
    )

    out = capsys.readouterr().out
    assert "too many: alpha (given) has 3 hits (over 2); use a narrower term" in out
    assert "hit: notes.md" not in out


@pytest.mark.parametrize("broken", [False, True])
def test_main_check_reports_broken_references_and_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], *, broken: bool
) -> None:
    target = "missing.md" if broken else "other.md"
    (tmp_path / "guide.md").write_text(
        f"[x]({target})\n```markdown\n[example](local.png)\n```\n", encoding="utf-8"
    )
    (tmp_path / "other.md").write_text("ok\n", encoding="utf-8")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "-A")

    assert main(["--check", "--root", str(tmp_path)]) == (1 if broken else 0)

    out = capsys.readouterr().out
    assert out == (
        "guide.md:1: link target is not tracked: missing.md\n" if broken else ""
    )
