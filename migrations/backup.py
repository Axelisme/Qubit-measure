"""Backups that a converter makes before it changes a file."""

import filecmp
import os
import shutil
from pathlib import Path


def keep_copy(path: Path, kept: Path) -> None:
    """Copy path to kept, creating its directories, and check the copy.

    An identical kept file, left by an interrupted run, is accepted. A different
    one raises FileExistsError and stays unchanged. Other I/O errors propagate.
    An interrupted copy leaves only <kept>.partial, which the next call replaces.
    """
    if not kept.exists():
        kept.parent.mkdir(parents=True, exist_ok=True)
        partial = kept.with_name(f"{kept.name}.partial")
        shutil.copy2(path, partial)
        os.replace(partial, kept)
    if not filecmp.cmp(path, kept, shallow=False):
        raise FileExistsError(f"{kept} exists and differs from {path}")
