"""In-memory Arb waveform port for dialog tests."""

import time
from typing import Literal, Never

from zcu_tools.resources.waveform_assets import (
    ArbWaveformData,
    ArbWaveformInfo,
    FormulaRecipe,
    render_formula_recipe,
)


class FakeArbAssets:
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
