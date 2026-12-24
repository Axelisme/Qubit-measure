"""Core-only two-line conditional spectroscopy; GUI attachment is explicit."""

from .._conditional_spectra import DipFit, SpectroscopyAnalysis
from .core import (
    SpectroscopyCfg,
    SpectroscopyExp,
    SpectroscopyOptions,
    SpectroscopyResult,
)

__all__ = [
    "DipFit",
    "SpectroscopyAnalysis",
    "SpectroscopyCfg",
    "SpectroscopyExp",
    "SpectroscopyOptions",
    "SpectroscopyResult",
]
