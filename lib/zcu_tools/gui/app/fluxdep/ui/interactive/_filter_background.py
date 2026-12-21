"""Prepare cross-spectrum display data without touching Qt or edit state."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from zcu_tools.analysis.fluxdep.cross_selection import CrossSelectionBackground
from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs
from zcu_tools.analysis.fluxdep.processing import onetone_background
from zcu_tools.analysis.fluxdep.twotone.detect import (
    TwoToneInputs,
    default_twotone_params,
    detect_source1,
    detect_source2,
    twotone_signal,
    twotone_source2_scan,
)
from zcu_tools.gui.app.fluxdep.state import SpectrumEntry
from zcu_tools.plotting.fluxdep.twotone import (
    TwoToneBackground,
    background_range,
    twotone_background,
)


@dataclass(frozen=True)
class FilterBackgroundFrame:
    """A prepared background mode with one aligned image per spectrum.

    images hold full grids, including NaN rows without complete IQ. one_tone
    maps OneTone names to fixed dip-depth limits. limits are the shared TwoTone
    defaults; distribution contains only TwoTone cells in the current units.
    """

    images: tuple[CrossSelectionBackground, ...]
    one_tone: dict[str, tuple[float, float]]
    limits: tuple[float, float]
    distribution: NDArray[np.float32]

    @property
    def one_tone_images(self) -> tuple[CrossSelectionBackground, ...]:
        """Return the drawable dip-depth images, independent of TwoTone mode."""
        return tuple(image for image in self.images if image.name in self.one_tone)


def compute_filter_backgrounds(
    spectra: tuple[SpectrumEntry, ...], kind: TwoToneBackground
) -> FilterBackgroundFrame:
    """Prepare a display frame from aligned entries captured on the owner loop.

    Use published TwoTone parameters or the spectrum's defaults. Map magnitude
    between its finite 1st and 99th percentiles (constant IQ is blank).
    OneTone shows dip depth with independent limits regardless of kind. Invalid
    detector parameters or grids raise ValueError. No supplied arrays are edited.
    """
    images: list[CrossSelectionBackground] = []
    fixed: dict[str, tuple[float, float]] = {}
    ranges: list[tuple[float, float]] = []
    distribution: list[NDArray[np.float32]] = []
    for entry in spectra:
        raw = entry.raw
        signals = raw["signals"]
        complete = np.asarray(np.isfinite(signals).all(axis=1))
        image = np.full(signals.shape, np.nan, dtype=np.float64)
        if entry.spec_type == "OneTone":
            if complete.any():
                depth = onetone_background(signals[complete])
                image[complete] = depth.values
                fixed[entry.name] = depth.vmin, depth.vmax
        else:
            values, limits = _twotone_layer(entry, complete, kind)
            image[complete] = values
            if np.isfinite(values).any():
                ranges.append(limits)
                distribution.append(values.ravel())
        fluxs = entry.flux_offset + raw["dev_values"] / entry.flux_period
        images.append(CrossSelectionBackground(entry.name, fluxs, raw["freqs"], image))
    limits = (
        (min(low for low, _ in ranges), max(high for _, high in ranges))
        if ranges
        else (0.0, 1.0)
    )
    cells = (
        np.concatenate(distribution) if distribution else np.empty(0, dtype=np.float32)
    )
    return FilterBackgroundFrame(tuple(images), fixed, limits, cells)


def _twotone_layer(
    entry: SpectrumEntry, complete: NDArray[np.bool_], kind: TwoToneBackground
) -> tuple[NDArray[np.float32], tuple[float, float]]:
    raw = entry.raw
    signals = raw["signals"][complete]
    if kind == "mag":
        magnitude = np.abs(signals).astype(np.float32)
        low, high = background_range(magnitude)
        if low == high:
            return np.zeros_like(magnitude), (0.0, 1.0)
        return np.clip((magnitude - low) / (high - low), 0, 1), (0.0, 1.0)
    if signals.shape[0] < 2:
        # The detector needs neighbouring traces; the region grid remains usable.
        return np.full(signals.shape, np.nan, dtype=np.float32), (0.0, 1.0)
    inputs = TwoToneInputs(
        FluxPickInputs(signals, raw["dev_values"][complete], raw["freqs"])
    )
    published = entry.twotone_state
    params = (
        published.params if published is not None else default_twotone_params(inputs)
    )
    if kind == "z":
        values = twotone_background(inputs, kind, signal=twotone_signal(inputs, params))
        criteria = detect_source1(inputs, params)
    else:
        values = twotone_background(
            inputs, kind, scan=twotone_source2_scan(inputs, params)
        )
        criteria = detect_source2(inputs, params)
    return values, background_range(values, criteria)
