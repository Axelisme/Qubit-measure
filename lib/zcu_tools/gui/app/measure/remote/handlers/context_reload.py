"""Installed-file reload wire contract."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from zcu_tools.gui.remote.wire import optional_str, require_str

from .point import InstalledFile

if TYPE_CHECKING:
    from ..service import RemoteControlAdapter


def h_context_reload(
    adapter: RemoteControlAdapter, params: Mapping[str, object]
) -> InstalledFile:
    """Validate/install one edited disk file and return its installed revision.

    params requires path and expected_revision, which names the installed base,
    not the candidate disk hash. A missing library or aliases base accepts null.
    Owner path/validation errors include the path; stale bases propagate
    revision_mismatch. Failures preserve disk and installed state. Holder
    admission belongs to dispatch; no retry, repair or selection change occurs.
    """
    file = adapter.context_control.reload_file(
        Path(require_str(params, "path")), optional_str(params, "expected_revision")
    )
    return {
        "document": file.document,
        "path": str(file.path),
        "revision": file.revision,
    }
