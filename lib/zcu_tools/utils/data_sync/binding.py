"""Bind checkout data directories to the physical Labdata tree."""

from __future__ import annotations

import stat
import sys
from contextlib import suppress
from pathlib import Path

from .settings import DATA_DIRS, is_link_entry

if sys.platform == "win32":
    import _winapi


def bind_checkout(checkout: Path, root: Path) -> None:
    """Create missing data links under checkout, leaving valid links in place.

    The absolute root is the selected LabData subdirectory. Check both link
    locations and physical targets before creating anything.
    Create missing target directories, then verify both links. Raise on an
    invalid binding or filesystem failure. Leave any directories or links
    created before the failure in place; never move data or save settings.
    """
    issues = _binding_issues(checkout, root, allow_missing=True)
    if issues:
        raise ValueError("\n".join(issues))
    for name in DATA_DIRS:
        target = root / name
        target.mkdir(parents=True, exist_ok=True)
        link = checkout / name
        if not link.exists(follow_symlinks=False):
            _create_link(link, target)
    issues = _binding_issues(checkout, root, allow_missing=False)
    if issues:
        raise ValueError("\n".join(issues))


def _binding_issues(checkout: Path, root: Path, *, allow_missing: bool) -> list[str]:
    links = [checkout / name for name in DATA_DIRS]
    issues: list[str] = []
    for link in links:
        target = root / link.name
        if problem := _target_problem(target, links):
            issues.append(
                f"{link}: {problem}; expected a physical directory at {target}."
            )
        problem = _link_problem(link, target)
        if problem and not (allow_missing and problem == "missing"):
            issues.append(f"{link}: {problem}; expected a link to {target}.")
    return issues


def _target_problem(target: Path, links: list[Path]) -> str | None:
    try:
        physical = target.resolve()
    except (OSError, RuntimeError) as exc:
        return f"cannot resolve target ({exc})"
    for link in links:
        if any(
            path.is_relative_to(link) or link.is_relative_to(path)
            for path in (target, physical)
        ):
            return f"target overlaps checkout data location {link}"
    if physical != target:
        return f"target aliases a different location ({physical})"
    for path in (target, *target.parents):
        try:
            mode = path.stat().st_mode
        except FileNotFoundError:
            continue
        except OSError as exc:
            return f"cannot inspect target ({exc})"
        return None if stat.S_ISDIR(mode) else f"target path contains a file ({path})"
    return None


def _link_problem(link: Path, target: Path) -> str | None:
    try:
        actual = _link_target(link)
        if not _same_target(actual, target):
            return f"wrong link (points to {actual})"
    except FileNotFoundError:
        return "missing"
    except (OSError, ValueError) as exc:
        return str(exc)
    return None


def _same_target(actual: Path, expected: Path) -> bool:
    # Use filesystem identity rather than assuming spelling implies equality.
    try:
        return actual.samefile(expected)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise ValueError(
            f"cannot compare target {actual} with {expected} ({exc})"
        ) from exc


def _link_target(link: Path) -> Path:
    try:
        entry = link.lstat()
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ValueError(f"cannot inspect link ({exc})") from exc
    if not is_link_entry(entry):
        raise ValueError(
            "existing directory" if stat.S_ISDIR(entry.st_mode) else "existing file"
        )
    try:
        target = link.resolve(strict=True)
        mode = target.stat().st_mode
    except FileNotFoundError as exc:
        raise ValueError(f"broken link ({exc})") from exc
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"cannot inspect link target ({exc})") from exc
    if not stat.S_ISDIR(mode):
        raise ValueError(f"non-directory target ({target})")
    return target


def _create_link(link: Path, target: Path) -> None:
    try:
        if sys.platform == "win32":
            _winapi.CreateJunction(str(target), str(link))
        else:
            link.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        message = f"Could not create checkout link {link} to {target}: {exc}"
        # CreateJunction can create a directory before setting its reparse tag.
        # If inspection also fails, report the original error.
        with suppress(OSError):
            if stat.S_ISDIR(link.lstat().st_mode) and not link.is_junction():
                message += (
                    "\nA plain directory is present at the link path. "
                    "Check it before retrying."
                )
        raise OSError(message) from exc
