"""Structural support for a single-tone rotating-frame generator."""

from ..kernel import SegmentTable
from ._rwa_fourier import EDGE_GHZ
from ._workload_facts import fixed_flux


def constant_row_supported(table: SegmentTable, row: int) -> bool:
    """Return whether the single constant RWA generator represents this row."""
    return (
        table.tones[row] == 1
        and table.envelopes[table.tone_envelope[row, 0]].kind == "constant"
        and abs(table.tone_frequency_ghz[row, 0]) >= EDGE_GHZ
        and fixed_flux(table, row)
    )


def single_gate_row_supported(table: SegmentTable, row: int) -> bool:
    """Return whether the covariant single gate represents this shaped row."""
    return (
        table.tones[row] == 1
        and table.envelopes[table.tone_envelope[row, 0]].kind == "sampled"
        and abs(table.tone_frequency_ghz[row, 0]) >= EDGE_GHZ
        and fixed_flux(table, row)
    )
