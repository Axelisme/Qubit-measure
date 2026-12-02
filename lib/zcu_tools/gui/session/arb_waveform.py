"""Host-neutral arbitrary waveform asset port and its preview result types.

The session service implements the port; the shared ARB dialog, Inspect and
each host's remote surface consume it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

from numpy.typing import ArrayLike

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
    ) -> ArbWaveformWriteStatus: ...

    def import_data(
        self,
        data_key: str,
        *,
        idata: ArrayLike,
        qdata: ArrayLike | None,
        time: ArrayLike,
    ) -> ArbWaveformInfo:
        """Create a raw asset in the current entry and return its metadata.

        data_key names an unused asset. Supply finite 1D I/Q arrays with
        |I+iQ| <= 1 (qdata=None for zero Q) and matching, strictly increasing
        time in µs starting at zero, within the repository's sample limits.
        No recipe is saved. Missing entry raises FailedPreconditionError;
        invalid input or any key collision raises ArbWaveformError. A collision
        has reason "data_key_exists" even if the key was just claimed.
        """
        ...

    def get_preview(self, data_key: str) -> ArbWaveformPreviewResult: ...

    def delete(self, data_key: str) -> None: ...

    def rename(self, old_data_key: str, new_data_key: str) -> None: ...
