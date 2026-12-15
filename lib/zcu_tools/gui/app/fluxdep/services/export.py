"""ExportService — write the spectrum collection to spectrums.hdf5.

Projects each entry with ``spectrum_result_from_entry`` and delegates to
``dump_spectrums``. The default path uses the entry layout
(``<entry>/fluxdep/spectrums.hdf5``); the directory is created only here,
at the command boundary, not on a pure query.
"""

from __future__ import annotations

import logging
import os
from collections import defaultdict

from zcu_tools.analysis.fluxdep.io import dump_spectrums
from zcu_tools.gui.app.analysis_project.entry import require_target
from zcu_tools.gui.app.fluxdep.state import FluxDepState, spectrum_result_from_entry
from zcu_tools.gui.expected_error import FailedPreconditionError

logger = logging.getLogger(__name__)

__all__ = [
    "default_export_path",
    "ExportService",
]


def default_export_path(result_path: str) -> str:
    """Return <entry result_path>/fluxdep/spectrums.hdf5 without creating it."""
    return os.path.join(result_path, "fluxdep", "spectrums.hdf5")


def _checkpoint_group_name(identity: str) -> str:
    if "/" not in identity:
        return identity
    parent, filename = os.path.split(identity)
    return os.path.basename(parent) if filename == "data.h5" else filename


class ExportService:
    """Exports the spectrum collection to a spectrums.hdf5 file."""

    def __init__(self, state: FluxDepState) -> None:
        self._state = state

    def default_path(self) -> str:
        """Return the opened entry intermediate path; reject no_entry."""
        return default_export_path(
            str(require_target(self._state.project).resource.result_path)
        )

    def export_spectrums(self, filepath: str | None = None, mode: str = "x") -> str:
        """Write every loaded spectrum to ``filepath`` (or the default path).

        Fast-fails if the collection is empty. ``mode`` is the h5py file mode
        (default ``"x"`` = create, fail if exists; pass ``"w"`` to overwrite).
        Returns the resolved path. An empty collection raises
        FailedPreconditionError (no_spectrums). An unaligned spectrum with
        points raises FailedPreconditionError (spectrum_not_aligned) before
        writing. Unaligned spectra without points can be exported.
        Raw files use their basename,
        except data.h5 uses its parent directory name; restored spectra keep
        their group names. Empty group names (checkpoint_name_invalid) and
        collisions (checkpoint_name_conflict) raise FailedPreconditionError
        before any file is created. Native I/O failures propagate.
        """
        if not self._state.spectrums:
            raise FailedPreconditionError(
                "no spectra to export", reason_code="no_spectrums"
            )

        identities_by_group: dict[str, list[str]] = defaultdict(list)
        for identity, entry in self._state.spectrums.items():
            # v2 cannot record that these points have no published alignment.
            if entry.point_count > 0 and not entry.aligned:
                raise FailedPreconditionError(
                    f"Align spectrum {identity!r} before exporting its points.",
                    reason_code="spectrum_not_aligned",
                )
            identities_by_group[_checkpoint_group_name(identity)].append(identity)
        if invalid := identities_by_group.get(""):
            raise FailedPreconditionError(
                "No checkpoint group name for: " + ", ".join(invalid),
                reason_code="checkpoint_name_invalid",
            )
        conflicts = [
            f"{group!r}: {', '.join(identities)}"
            for group, identities in identities_by_group.items()
            if len(identities) > 1
        ]
        if conflicts:
            raise FailedPreconditionError(
                "Duplicate checkpoint group names:\n" + "\n".join(conflicts),
                reason_code="checkpoint_name_conflict",
            )

        path = filepath if filepath is not None else self.default_path()
        spectrums = {
            group: spectrum_result_from_entry(self._state.spectrums[identities[0]])
            for group, identities in identities_by_group.items()
        }
        dump_spectrums(path, spectrums, mode=mode)
        logger.debug("export_spectrums: %d spectra -> %r", len(spectrums), path)
        return path
