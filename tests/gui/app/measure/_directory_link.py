"""Create and remove real directory links in Results Browser fixture trees."""

import sys
from pathlib import Path

if sys.platform == "win32":
    import _winapi


def link_directory(link: Path, target: Path) -> None:
    """Create a Windows junction or, on other platforms, a directory symlink."""
    if sys.platform == "win32":
        _winapi.CreateJunction(str(target), str(link))
        assert link.is_junction()
    else:
        link.symlink_to(target, target_is_directory=True)


def unlink_directory_link(link: Path) -> None:
    """Remove the fixture link without changing its target."""
    if link.is_junction():
        link.rmdir()
    else:
        link.unlink()
