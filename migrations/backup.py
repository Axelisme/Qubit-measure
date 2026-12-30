"""Backups that a converter makes before it changes a file."""

import filecmp
import shutil
from pathlib import Path


def keep_copy(path: Path, kept: Path) -> None:
    """Copy path to kept, creating its directories, and check the copy.

    An identical kept file, left by an interrupted run, is accepted. A different
    one raises FileExistsError and stays unchanged. Other I/O errors propagate.
    """
    if not kept.exists():
        kept.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, kept)
    if not filecmp.cmp(path, kept, shallow=False):
        raise FileExistsError(f"{kept} exists and differs from {path}")
