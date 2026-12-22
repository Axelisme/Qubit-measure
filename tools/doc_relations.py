"""List the tracked documents a code change can make stale, and check document references."""

from __future__ import annotations

import argparse
import ast
import posixpath
import re
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from typing import Final
from unicodedata import category
from urllib.parse import unquote

import _support
from markdown_it import MarkdownIt
from markdown_it.token import Token

_RECORD: Final = re.compile(r"ADR-(\d{4})|adr/(?:retired/)?(\d{4})-")
_RECORD_PATH: Final = re.compile(r"^docs/adr/(?:retired/)?(\d{4})-[^/]+\.md$")
_LINK: Final = re.compile(r"\]\(([^)\s]+)\)")
_FENCE: Final = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
# Match an escape, a pair of equal backtick runs, or an unmatched run.
_CODE_SPAN: Final = re.compile(r"\\[\\`]|(`+)(?!`).+?(?<!`)\1(?!`)|`+", re.DOTALL)
_HEADING: Final = re.compile(r"^ {0,3}#{1,6}[ \t]+(.+)$")
_HEADING_MARKDOWN: Final = MarkdownIt("commonmark")
_LINE_ANCHOR: Final = re.compile(r"\.py#L\d+")
_DEFAULT_MAX_HITS: Final = 40
# A record cited by more documents than this governs the whole repository; its citers are
# not candidates for one change.
_MAX_CITERS: Final = 8


@dataclass(frozen=True)
class Related:
    """A document tied to a change through the reference graph.

    path is the document's repo-relative POSIX path. reason names the changed
    path or the decision record that ties it to the change.
    """

    path: str
    reason: str


@dataclass(frozen=True)
class Term:
    """A literal to search documents for.

    text is the literal. source is "removed name", "changed name",
    "changed path" or "given".
    """

    text: str
    source: str


@dataclass(frozen=True)
class Hit:
    """One document line containing a term.

    term is the term text, path the document's repo-relative POSIX path, line
    the 1-based line number and text the stripped line.
    """

    term: str
    path: str
    line: int
    text: str


@dataclass(frozen=True)
class Violation:
    """A broken reference.

    path is the document's repo-relative POSIX path, line the 1-based line
    number and reason a human-readable description naming the reference.
    """

    path: str
    line: int
    reason: str


def _is_snapshot(path: str) -> bool:
    """Return whether a file records a past design that code changes do not update.

    The discussion index is current navigation, not a historical record.
    """
    return path.startswith("docs/adr/retired/") or (
        path.startswith("docs/discussions/") and path != "docs/discussions/INDEX.md"
    )


def _records(text: str) -> set[str]:
    return {first or second for first, second in _RECORD.findall(text)}


def _readme_chain(changed: Sequence[str], sources: Mapping[str, str]) -> dict[str, str]:
    """README.md of every ancestor directory of a changed path, with its reason."""
    found: dict[str, str] = {}
    for path in changed:
        for parent in PurePosixPath(path).parents:
            readme = "README.md" if str(parent) == "." else f"{parent}/README.md"
            if readme in sources:
                found.setdefault(readme, f"README chain of {path}")
    return found


def _cited_records(
    changed: Sequence[str], readmes: Sequence[str], sources: Mapping[str, str]
) -> dict[str, str]:
    """Record number -> the document citing it; a README wins over a changed file."""
    cited: dict[str, str] = {}
    for path in (*changed, *readmes):
        for number in sorted(_records(sources.get(path, ""))):
            if path in readmes or number not in cited:
                cited[number] = path
    return cited


def _other_citers(
    cited: Mapping[str, str], skip: Mapping[str, str], sources: Mapping[str, str]
) -> dict[str, list[str]]:
    """Record number -> live documents citing it, apart from records and skip."""
    citers: dict[str, list[str]] = {number: [] for number in cited}
    for path, text in sorted(sources.items()):
        if not path.endswith(".md") or _is_snapshot(path) or path in skip:
            continue
        if _RECORD_PATH.match(path) is None:
            for number in _records(text) & cited.keys():
                citers[number].append(path)
    return citers


def related_documents(
    changed: Sequence[str], sources: Mapping[str, str]
) -> tuple[Related, ...]:
    """List live Markdown documents tied to changed paths by the reference graph.

    changed holds repo-relative POSIX paths. sources maps repo-relative POSIX
    paths to text and must contain every tracked Markdown document; a changed
    file present in sources also contributes the records it cites.

    Three kinds of document are returned, one entry per path, sorted by path:
    every README.md in a changed path's ancestor directories; every
    docs/adr/NNNN-*.md whose number those READMEs or the changed files cite as
    ADR-NNNN or by an adr/NNNN- link; and every other live document citing one
    of those numbers. A record with more than eight other citers is listed
    without them, and its reason says how many were left out. Discussion
    snapshots and retired ADRs are skipped.
    """
    found = _readme_chain(changed, sources)
    cited = _cited_records(changed, sorted(found), sources)
    citers = _other_citers(cited, found, sources)
    for path in sorted(sources):
        record = _RECORD_PATH.match(path)
        if record is None or _is_snapshot(path) or record[1] not in cited:
            continue
        reason = f"ADR-{record[1]} cited by {cited[record[1]]}"
        if len(citers[record[1]]) > _MAX_CITERS:
            reason += f"; its {len(citers[record[1]])} other citers are not listed"
        found[path] = reason
    for number in sorted(cited):
        for path in citers[number] if len(citers[number]) <= _MAX_CITERS else ():
            previous = found.get(path)
            found[path] = (
                f"{previous}, ADR-{number}" if previous else f"cites ADR-{number}"
            )
    return tuple(Related(path, reason) for path, reason in sorted(found.items()))


def _definitions(source: str) -> dict[str, str]:
    """Public top-level functions, classes and upper-case constants, each as a dump."""
    found: dict[str, str] = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            if not node.name.startswith("_"):
                found[node.name] = ast.dump(node)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.isupper():
                    found[target.id] = ast.dump(node.value)
    return found


def search_terms(
    before: Mapping[str, str], after: Mapping[str, str]
) -> tuple[Term, ...]:
    """Derive search terms from changed Python sources.

    before and after map repo-relative POSIX paths to source text; a path
    missing from one side was added or deleted. For each path the public
    top-level functions, classes and upper-case constants are compared: a name
    only in before is a "removed name", a name whose definition differs is a
    "changed name". Each path also yields its last two components as a
    "changed path". Method names are left out because they match unrelated
    prose. Terms are deduplicated and sorted by text.

    Raise SyntaxError when a source does not parse.
    """
    terms: dict[str, str] = {}
    for path in sorted(before.keys() | after.keys()):
        old = _definitions(before[path]) if path in before else {}
        new = _definitions(after[path]) if path in after else {}
        for name in old.keys() - new.keys():
            terms[name] = "removed name"
        for name in old.keys() & new.keys():
            if old[name] != new[name]:
                terms.setdefault(name, "changed name")
        terms["/".join(PurePosixPath(path).parts[-2:])] = "changed path"
    return tuple(Term(text, source) for text, source in sorted(terms.items()))


def find_hits(terms: Sequence[Term], documents: Mapping[str, str]) -> tuple[Hit, ...]:
    """Find the lines of live documents that contain a term.

    documents maps repo-relative POSIX paths to text. A "changed path" term
    matches as a substring; every other term matches only as a whole word.
    Discussion snapshots and retired ADRs are skipped. Hits are ordered by
    term in the given order, then by path and line.
    """
    hits: list[Hit] = []
    for term in terms:
        if term.source == "changed path":
            pattern = re.compile(re.escape(term.text))
        else:
            pattern = re.compile(rf"(?<!\w){re.escape(term.text)}(?!\w)")
        for path, text in sorted(documents.items()):
            if _is_snapshot(path):
                continue
            for number, line in enumerate(text.splitlines(), 1):
                if pattern.search(line):
                    hits.append(Hit(term.text, path, number, line.strip()))
    return tuple(hits)


def _unfenced_lines(text: str) -> Iterator[tuple[int, str]]:
    """Yield lines outside fenced code with their original line numbers."""
    fence = ""
    for number, line in enumerate(text.splitlines(), 1):
        marker = _FENCE.match(line)
        if fence:
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
            continue
        if marker and (marker[1].startswith("~") or "`" not in marker[2]):
            fence = marker[1]
            continue
        yield number, line


def _mask_code_spans(text: str) -> str:
    def mask(match: re.Match[str]) -> str:
        if match[1] is None:
            return match[0]
        return re.sub(r"[^\n]", " ", match[0])

    return _CODE_SPAN.sub(mask, text)


def _reference_lines(text: str) -> Iterator[tuple[int, str]]:
    """Yield unfenced lines with code spans masked, preserving line numbers."""
    start = 0
    prose: list[str] = []
    for number, line in _unfenced_lines(text):
        standalone = not line.strip() or _HEADING.match(line) is not None
        if prose and (standalone or number != start + len(prose)):
            yield from enumerate(_mask_code_spans("\n".join(prose)).split("\n"), start)
            prose.clear()
        if standalone:
            yield number, _mask_code_spans(line)
        else:
            if not prose:
                start = number
            prose.append(line)
    if prose:
        yield from enumerate(_mask_code_spans("\n".join(prose)).split("\n"), start)


def _visible_text(tokens: Sequence[Token]) -> Iterator[str]:
    for token in tokens:
        if token.type in {"text", "code_inline"}:
            yield token.content
        elif token.type == "image":
            yield from _visible_text(token.children or ())


def _heading_slug(heading: str) -> str:
    """Build a GitHub-style slug from the visible text of an ATX heading."""
    source = re.sub(r"[ \t]+#+[ \t]*$", "", heading).strip()
    [inline] = _HEADING_MARKDOWN.parseInline(source)
    text = "".join(_visible_text(inline.children or ()))
    return "".join(
        "-" if char.isspace() else char
        for char in text.lower()
        if char in "-_" or char.isspace() or category(char)[0] in "LNM"
    )


class _ExplicitAnchors(HTMLParser):
    """Collect id and name values on HTML anchor elements."""

    def __init__(self) -> None:
        super().__init__()
        self.names: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            self.names.update(
                value for key, value in attrs if key in {"id", "name"} and value
            )


def _anchors(text: str) -> set[str]:
    """Collect explicit and heading anchors outside fenced code."""
    explicit = _ExplicitAnchors()
    anchors: set[str] = set()
    suffixes: dict[str, int] = {}
    for _, line in _reference_lines(text):
        explicit.feed(line + "\n")
    for _, line in _unfenced_lines(text):
        heading = _HEADING.match(line)
        if not heading:
            continue
        base = slug = _heading_slug(heading[1])
        suffix = suffixes.get(base, 0)
        while slug in anchors:
            suffix += 1
            slug = f"{base}-{suffix}"
        anchors.add(slug)
        suffixes[base] = suffix
    explicit.close()
    return anchors | explicit.names


def _link_problem(
    path: str, target: str, targets: frozenset[str], anchors: Mapping[str, set[str]]
) -> str | None:
    """Return the reason a local link is invalid, or None if valid or out of scope."""
    if "://" in target or target.startswith("mailto:"):
        return None
    file, _, fragment = target.partition("#")
    resolved = (
        posixpath.normpath(posixpath.join(posixpath.dirname(path), file))
        if file
        else path
    )
    check_anchor = bool(fragment) and resolved.endswith(".md")
    if _LINE_ANCHOR.search(target):
        return f"link pins a line number: {target}"
    if resolved not in targets:
        return f"link target is not tracked: {target}"
    if check_anchor and unquote(fragment) not in anchors.get(resolved, ()):
        return f"link anchor does not exist: {target}"
    return None


def check_references(
    documents: Mapping[str, str], tracked: frozenset[str]
) -> tuple[Violation, ...]:
    """Check relative links and ADR citations in tracked Markdown.

    documents maps tracked repo-relative POSIX Markdown paths to text; tracked
    holds every tracked repo-relative POSIX path. A relative link must resolve
    to a tracked file or a directory containing one, and must not pin a line
    with a .py#L<n> anchor. Nonempty fragments of links to Markdown,
    including same-page links, must resolve to anchors. External links are
    skipped. Code spans and fenced code do not contain links or explicit
    anchors. Every ADR-NNNN, including in fenced code, must match a tracked
    docs/adr/NNNN-*.md, retired or not. Discussion snapshots and retired ADRs
    follow the same link rules, but their ADR-NNNN citations are not checked.
    Violations are ordered by path, then line.
    """
    numbers = {match[1] for match in map(_RECORD_PATH.match, tracked) if match}
    targets = tracked | {
        str(parent) for path in tracked for parent in PurePosixPath(path).parents
    }
    anchors = {path: _anchors(text) for path, text in documents.items()}
    found: list[Violation] = []
    for path, text in sorted(documents.items()):
        links = {number: _LINK.findall(line) for number, line in _reference_lines(text)}
        for number, line in enumerate(text.splitlines(), 1):
            for target in links.get(number, ()):
                reason = _link_problem(path, target, targets, anchors)
                if reason is not None:
                    found.append(Violation(path, number, reason))
            if not _is_snapshot(path):
                for record in re.findall(r"ADR-(\d{4})", line):
                    if record not in numbers:
                        found.append(
                            Violation(
                                path, number, f"record does not exist: ADR-{record}"
                            )
                        )
    return tuple(found)


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, check=True
    ).stdout.decode("utf-8")


def _tracked(root: Path) -> tuple[str, ...]:
    return tuple(path for path in _git(root, "ls-files", "-z").split("\0") if path)


def _read(root: Path, paths: Sequence[str]) -> dict[str, str]:
    return {
        path: (root / path).read_text(encoding="utf-8")
        for path in paths
        if (root / path).is_file()
    }


def _read_changed(root: Path, paths: Sequence[str]) -> dict[str, str]:
    """Read changed files for ADR citations; Markdown and Python stay UTF-8."""
    sources: dict[str, str] = {}
    for path in paths:
        if not (root / path).is_file():
            continue
        data = (root / path).read_bytes()
        try:
            sources[path] = data.decode("utf-8")
        except UnicodeDecodeError:
            # Only non-document, non-Python content may omit ADR citations.
            if path.endswith((".md", ".py")):
                raise
    return sources


@dataclass(frozen=True)
class _Changes:
    """Changed repo-relative POSIX paths, and Python sources before and after."""

    paths: tuple[str, ...]
    before: Mapping[str, str]
    after: Mapping[str, str]


def _diff_changes(root: Path, base: str) -> _Changes:
    """Read what differs between the base commit and the working tree."""
    changed: list[str] = []
    before: dict[str, str] = {}
    for line in _git(root, "diff", "--name-status", "-M", base).splitlines():
        status, old, *renamed = line.split("\t")
        changed.extend([old, *renamed])
        if old.endswith(".py") and not status.startswith("A"):
            before[old] = _git(root, "show", f"{base}:{old}")
    changed.extend(
        path
        for path in _git(
            root, "ls-files", "--others", "--exclude-standard", "-z"
        ).split("\0")
        if path
    )
    after = _read(root, [path for path in changed if path.endswith(".py")])
    return _Changes(tuple(changed), before, after)


def _planned_changes(
    parser: argparse.ArgumentParser,
    root: Path,
    tracked: Sequence[str],
    planned: Sequence[str],
) -> _Changes:
    """Treat every tracked file at or below the planned paths as about to go away."""
    changed: set[str] = set()
    for target in planned:
        below = {path for path in tracked if PurePosixPath(path).is_relative_to(target)}
        if not below:
            parser.error(f"--plan: no tracked file at or below {target}")
        changed |= below
    paths = tuple(sorted(changed))
    # Other files define no names; empty text still makes their paths search terms.
    before = dict.fromkeys(paths, "")
    before.update(_read(root, [path for path in paths if path.endswith(".py")]))
    return _Changes(paths, before, {})


def _comparison_base(parser: argparse.ArgumentParser, root: Path, ref: str) -> str:
    try:
        return _support.merge_base(root, ref)
    except _support.MergeBaseError as error:
        parser.error(str(error))


def main(argv: list[str] | None = None) -> int:
    """Print the documents and lines a change touches, or check all references.

    `doc_relations.py <base>` compares the ref's merge-base with HEAD against
    the working tree under --root (default: this checkout). This excludes later
    work on a moving base branch but includes uncommitted and untracked changes.
    It prints one `related:` line per
    document from related_documents, then one `hit:` line per line found by
    find_hits for the terms of search_terms plus each --term, as
    `hit: <path>:<line>: <term> (<source>): <text>`. A term with more than
    --max-hits hits prints one `too many:` line instead. Returns 0 after a
    comparison, or exits with code 2 if the base cannot be resolved.

    `doc_relations.py --plan <path>...` prints the same report before any diff
    exists. Paths are repo-relative tracked files or directories; every tracked
    file at or below them counts as about to be moved or removed, so all their
    paths are searched, and all public names of the Python files as removed
    names. Exits with code 2 when a path has no tracked file.

    `doc_relations.py --check` runs check_references over every tracked
    Markdown document, prints `<path>:<line>: <reason>` per violation and
    returns 1 when there is any, else 0.

    Changed files that are not valid UTF-8 contribute no ADR citations,
    except Markdown and Python files, whose decoding errors propagate.
    All changed paths still contribute to the README chain.
    argv=None reads sys.argv. Other Git and I/O errors propagate.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "base",
        nargs="?",
        help="compare with this ref's merge-base with HEAD, not a moving branch's tip",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="check tracked Markdown references instead of a diff",
    )
    mode.add_argument(
        "--plan",
        nargs="+",
        metavar="PATH",
        help="report as if these tracked files or directories were about to move",
    )
    parser.add_argument(
        "--term",
        action="append",
        default=[],
        help="additional literal search term; repeatable",
    )
    parser.add_argument(
        "--max-hits",
        type=int,
        default=_DEFAULT_MAX_HITS,
        help="summarize terms exceeding this hit count (default: 40)",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="checkout to inspect (default: this checkout)",
    )
    options = parser.parse_args(argv)
    root: Path = options.root
    tracked = _tracked(root)
    documents = _read(root, [path for path in tracked if path.endswith(".md")])
    if options.check:
        violations = check_references(documents, frozenset(tracked))
        for item in violations:
            print(f"{item.path}:{item.line}: {item.reason}")
        return 1 if violations else 0

    if options.plan:
        changes = _planned_changes(parser, root, tracked, options.plan)
    else:
        changes = _diff_changes(root, _comparison_base(parser, root, options.base))
    for item in related_documents(
        changes.paths, {**documents, **_read_changed(root, changes.paths)}
    ):
        print(f"related: {item.path}  ({item.reason})")
    terms = (
        *search_terms(changes.before, changes.after),
        *(Term(text, "given") for text in options.term),
    )
    sources = {term.text: term.source for term in terms}
    hits = find_hits(terms, documents)
    for term in terms:
        own = [hit for hit in hits if hit.term == term.text]
        if len(own) > options.max_hits:
            print(
                f"too many: {term.text} ({term.source}) has {len(own)} hits"
                f" (over {options.max_hits}); use a narrower term"
            )
            continue
        for hit in own:
            print(
                f"hit: {hit.path}:{hit.line}: {hit.term} ({sources[hit.term]}): {hit.text}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
