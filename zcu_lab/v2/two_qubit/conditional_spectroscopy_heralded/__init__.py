"""Core-only heralded conditional spectroscopy; GUI attachment is explicit."""

from .._conditional_spectra import SpectroscopyAnalysis
from .core import (
    HeraldedSpectroscopyCfg,
    HeraldedSpectroscopyExp,
    HeraldedSpectroscopyResult,
    SpectroscopyOptions,
)

__all__ = [
    "HeraldedSpectroscopyCfg",
    "HeraldedSpectroscopyExp",
    "HeraldedSpectroscopyResult",
    "SpectroscopyAnalysis",
    "SpectroscopyOptions",
]
