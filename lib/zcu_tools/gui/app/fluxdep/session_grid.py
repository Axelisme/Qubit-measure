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

    source owns the unopened grid's native order. rows and columns map
    ascending GUI device/frequency indices back into source. complete marks
    finite-IQ rows in GUI order; Align and Sample omit the remaining rows.
    Filter still uses all cells with physical coordinates. None of these
    projections modifies the file-grid arrays.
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
        complete = np.asarray(np.isfinite(source.signals[rows, :]).all(axis=1))
        return cls(source, rows, columns, complete)

    def ordered(self) -> SpectrumData:
        """Return ordered GUI float64 axes and complex128 IQ; blank incomplete rows."""
        dev = np.asarray(self.source.dev_values[self.rows], dtype=np.float64)
        freqs = np.asarray(self.source.freqs_ghz[self.columns], dtype=np.float64)
        signals = np.asarray(
            self.source.signals[np.ix_(self.rows, self.columns)], dtype=np.complex128
        )
        signals[~self.complete, :] = np.nan
        return SpectrumData(
            dev_values=dev,
            fluxs=dev + 0.5,
            freqs=freqs,
            signals=signals,
        )

    def project_mask(
        self, mask: NDArray[np.bool_], *, sample: bool
    ) -> NDArray[np.bool_]:
        """Map v3 cells to the ordered Filter or complete-row Sample grid."""
        return mask[
            np.ix_(self.rows[self.complete] if sample else self.rows, self.columns)
        ]

    def file_mask(self, mask: NDArray[np.bool_], *, sample: bool) -> NDArray[np.bool_]:
        """Map an editor mask back to v3, keeping original unseen Sample cells."""
        original = self.source.twotone
        result = (
            original.mask.copy()
            if sample and original is not None
            else np.ones(self.source.signals.shape, dtype=np.bool_)
        )
        result[
            np.ix_(self.rows[self.complete] if sample else self.rows, self.columns)
        ] = mask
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
