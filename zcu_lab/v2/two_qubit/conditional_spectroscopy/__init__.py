"""Core-only two-line conditional spectroscopy; GUI attachment is explicit."""

from .core import (
    SpectroscopyCfg,
    SpectroscopyExp,
    SpectroscopyOptions,
    SpectroscopyResult,
)

__all__ = [
    "SpectroscopyCfg",
    "SpectroscopyExp",
    "SpectroscopyOptions",
    "SpectroscopyResult",
]
