"""Synthetic assets and visible observations for Arb dialog scenarios."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Never

import numpy as np
from PIL import Image
from zcu_tools.resources.waveform_assets import (
    ArbWaveformData,
    ArbWaveformInfo,
    FormulaRecipe,
    render_formula_recipe,
)

from tests.gui._user_input import ComponentDriver


class FakeWaveformAssets:
    def __init__(self) -> None:
        self.assets: dict[str, ArbWaveformData] = {}

    def list_infos(self) -> list[ArbWaveformInfo]:
        return [
            ArbWaveformInfo(
                data_key=name,
                duration=data.duration,
                sample_count=int(data.time.size),
                has_q=data.has_q,
                peak_abs=data.peak_abs,
                has_recipe=data.recipe is not None,
                mtime=time.time(),
                file_size=0,
                recipe=data.recipe,
            )
            for name, data in sorted(self.assets.items())
        ]

    def list_data_keys(self) -> list[str]:
        return sorted(self.assets)

    def load_data(self, data_key: str) -> ArbWaveformData:
        return self.assets[data_key]

    def set_formula(
        self,
        data_key: str,
        recipe: FormulaRecipe | dict[str, object],
        *,
        overwrite: bool = False,
    ) -> Literal["created", "overwritten"]:
        if data_key in self.assets and not overwrite:
            raise RuntimeError("exists")
        self.assets[data_key] = render_formula_recipe(recipe)
        return "overwritten" if overwrite else "created"

    def get_preview(self, data_key: str) -> Never:
        raise AssertionError("The dialog must render locally, not request a remote PNG")

    def rename(self, old_data_key: str, new_data_key: str) -> None:
        self.assets[new_data_key] = self.assets.pop(old_data_key)

    def delete(self, data_key: str) -> None:
        del self.assets[data_key]


@dataclass(frozen=True)
class PlotGeometry:
    left: float
    top: float
    width: float
    height: float
    cursor_fraction: float | None

    def point(self, fraction: float) -> tuple[int, int]:
        return round(self.left + fraction * self.width), round(
            self.top + self.height / 2
        )


def plot_geometry(driver: ComponentDriver, screenshot: Path) -> PlotGeometry:
    """Measure the visible spines and interior cursor, not the widget transform."""
    window = next(
        widget
        for widget in driver.visible().widgets
        if widget.kind == "ArbWaveformDialog"
    )
    preview = driver.observe(object_name="arb_preview")
    assert window.bounds is not None and preview.bounds is not None
    wx, wy, window_width, _ = window.bounds
    x, y, width, height = preview.bounds
    with Image.open(screenshot) as image:
        scale = image.width / window_width
        pixels = np.asarray(
            image.crop(
                (
                    round((x - wx) * scale),
                    round((y - wy) * scale),
                    round((x - wx + width) * scale),
                    round((y - wy + height) * scale),
                )
            ).convert("RGB")
        )
    # Gridlines are light, traces are colored, and tick labels do not span either strip.
    dark = np.max(pixels, axis=2) < 160
    spine_cols = np.flatnonzero(
        np.mean(dark[round(0.4 * height * scale) : round(0.6 * height * scale)], axis=0)
        > 0.8
    )
    assert spine_cols.size >= 2
    left, right = int(spine_cols[0]), int(spine_cols[-1])
    spine_rows = np.flatnonzero(
        np.mean(
            dark[:, round(0.9 * left + 0.1 * right) : round(0.6 * left + 0.4 * right)],
            axis=1,
        )
        > 0.8
    )
    assert spine_rows.size >= 2
    top, bottom = int(spine_rows[0]), int(spine_rows[-1])
    cursor = spine_cols[(spine_cols > left + 2) & (spine_cols < right - 2)]
    return PlotGeometry(
        x + left / scale,
        y + top / scale,
        (right - left) / scale,
        (bottom - top) / scale,
        float((cursor.mean() - left) / (right - left)) if cursor.size else None,
    )


def plot_point(
    driver: ComponentDriver, screenshot: Path, fraction: float
) -> tuple[int, int]:
    return plot_geometry(driver, screenshot).point(fraction)


def readouts(driver: ComponentDriver) -> tuple[float, ...]:
    values: list[float] = []
    for name in ("i", "q", "abs"):
        label = driver.observe(object_name=f"arb_preview_{name}")
        assert label.fully_visible and label.caption_fits, label
        values.append(float(label.text.split(":")[1]))
    return tuple(values)
