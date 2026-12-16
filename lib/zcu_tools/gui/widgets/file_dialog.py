"""Neutral filesystem helpers for GUI file-dialog starting directories."""

from __future__ import annotations

import os


def nearest_existing(path: str) -> str:
    """Return the nearest existing directory at or above the given path.

    Resolve a relative path against the working directory. Return an existing
    directory itself, or search upward for a file or missing target. Return an
    empty string for an empty path or if there is no existing directory.
    """
    path = os.path.abspath(path) if path else ""
    while path and not os.path.isdir(path):
        parent = os.path.dirname(path)
        if parent == path:  # reached the filesystem root
            return ""
        path = parent
    return path
