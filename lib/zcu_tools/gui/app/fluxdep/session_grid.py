"""Keep file-grid coordinates separate from spectrum editor coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from zcu_tools.analysis.fluxdep.onetone import OneTonePickState
from zcu_tools.analysis.spectrum import SpectrumData
from zcu_tools.resources.fluxdep_session_file import FluxdepSpectrum


@dataclass(frozen=True)
class SessionGrid:
    """Original v3 grid plus reversible index maps for the GUI.

    Filter uses the ordered device/frequency grid, which still has physical
    cell coordinates for incomplete traces. Align and Sample use only rows
    with complete finite IQ. No operation here changes the file-grid arrays.
    """

    source: FluxdepSpectrum
    rows: NDArray[np.intp]
    columns: NDArray[np.intp]
    complete: NDArray[np.bool_]

    @classmethod
    def from_spectrum(cls, source: FluxdepSpectrum) -> SessionGrid:
        """Build an ordered view and mark rows with nonfinite IQ as incomplete."""
        rows = np.argsort(source.dev_values, kind="stable")
        columns = np.argsort(source.freqs_ghz, kind="stable")
        return cls(source, rows, columns, np.isfinite(source.signals[rows, :]).all(axis=1))

    def ordered(self) -> SpectrumData:
        """Return the complete ordered axes and IQ with nonfinite cells blanked."""
        dev = self.source.dev_values[self.rows]
        signals = self.source.signals[np.ix_(self.rows, self.columns)]
        signals[~self.complete, :] = np.nan
        return SpectrumData(
            dev_values=dev,
            fluxs=dev + 0.5,
            freqs=self.source.freqs_ghz[self.columns],
            signals=signals,
        )

    def project_mask(self, mask: NDArray[np.bool_], *, sample: bool) -> NDArray[np.bool_]:
        """Map v3 cells to the ordered Filter or complete-row Sample grid."""
        return mask[np.ix_(self.rows[self.complete] if sample else self.rows, self.columns)]

    def file_mask(self, mask: NDArray[np.bool_], *, sample: bool) -> NDArray[np.bool_]:
        """Map an editor mask back to v3, keeping original unseen Sample cells."""
        original = self.source.twotone
        result = (
            original.mask.copy()
            if sample and original is not None
            else np.ones(self.source.signals.shape, dtype=np.bool_)
        )
        result[np.ix_(self.rows[self.complete] if sample else self.rows, self.columns)] = mask
        return result

    def project_peaks(self, saved: OneTonePickState) -> OneTonePickState:
        """Use only the published peaks with a complete row in the editor."""
        visible = tuple(
            index
            for index, row in enumerate(self.rows[self.complete])
            if row in saved.peak_indices
        )
        return OneTonePickState(threshold=saved.threshold, peak_indices=visible)

    def file_peaks(self, state: OneTonePickState) -> OneTonePickState:
        """Map peaks from a Sample publication back to indices into original IQ."""
        rows = self.rows[self.complete]
        indices = tuple(sorted(int(rows[index]) for index in state.peak_indices))
        return OneTonePickState(threshold=state.threshold, peak_indices=indices)
