"""Frequency variant of the T1WithToneSweep experiment."""

from typing import Annotated, ClassVar, Literal

from zcu_tools.cfg_model import FieldMeta
from zcu_tools.experiment import AxesSpec
from zcu_tools.program.v2 import SweepCfg

from .core import (
    T1WithToneSweepBase,
    T1WithToneSweepCommonCfg,
    T1WithToneSweepResult,
    tone_sweep_axes,
)


class T1WithToneSweepFreqCfg(T1WithToneSweepCommonCfg):
    """Require a probe frequency sweep in MHz."""

    freq: Annotated[SweepCfg, FieldMeta(label="Frequency", unit="MHz")]


class T1WithToneSweepFreqExp(T1WithToneSweepBase[T1WithToneSweepFreqCfg]):
    """Measure relaxation versus probe length and probe frequency."""

    _scan_field: ClassVar[Literal["gain", "freq"]] = "freq"
    _scan_label: ClassVar[str] = "Probe frequency (MHz)"

    AXES_SPEC: ClassVar[AxesSpec[T1WithToneSweepResult, T1WithToneSweepFreqCfg]] = (
        tone_sweep_axes(
            T1WithToneSweepFreqCfg,
            tag="singleshot/t1_tone_sweep/freq",
            outer_axis=AxesSpec.Axis("xs", label="Sweep Value", unit="Hz", scale=1e6),
        )
    )

    def _outer_sweep(self, cfg: T1WithToneSweepFreqCfg) -> SweepCfg:
        return cfg.freq
