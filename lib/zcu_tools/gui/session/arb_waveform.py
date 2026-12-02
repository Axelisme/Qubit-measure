"""Host-neutral arbitrary waveform asset port and its preview result types.

The session service implements the port; the shared ARB dialog, Inspect and
each host's remote surface consume it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

from zcu_tools.resources.waveform_assets import (
    ArbWaveformData,
    ArbWaveformInfo,
    FormulaRecipe,
)

type ArbWaveformWriteStatus = Literal["created", "overwritten"]


@dataclass(frozen=True)
class ArbWaveformPreviewResult:
    recipe: FormulaRecipe | None
    figure_path: str


class ArbWaveformKeys(Protocol):
    """Read capability used by cfg option sources."""

    def list_data_keys(self) -> list[str]: ...


class ArbWaveformPort(ArbWaveformKeys, Protocol):
    """Entry-scoped asset operations; saving never requests a preview.

    Successful mutations advance the asset revision once. Preview failures do
    not undo saved assets or their revisions. Rename/delete do not rewrite refs.
    """

    def list_infos(self) -> list[ArbWaveformInfo]: ...

    def load_data(self, data_key: str) -> ArbWaveformData: ...

    def set_formula(
        self,
        data_key: str,
        recipe: FormulaRecipe | dict[str, object],
        *,
        overwrite: bool,
    ) -> ArbWaveformWriteStatus:
        """Render and save recipe and samples under data_key in the current entry.

        Return "created" or "overwritten". With overwrite=False, reject even
        a late collision with ArbWaveformError(reason="data_key_exists").
        Invalid keys or recipes raise ArbWaveformError, a missing entry raises
        FailedPreconditionError, and filesystem errors propagate.
        """
        ...

    def get_preview(self, data_key: str) -> ArbWaveformPreviewResult: ...

    def delete(self, data_key: str) -> None: ...

    def rename(self, old_data_key: str, new_data_key: str) -> None: ...
