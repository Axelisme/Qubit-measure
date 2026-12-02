"""Gain variant of the T1WithToneSweep experiment."""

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


class T1WithToneSweepGainCfg(T1WithToneSweepCommonCfg):
    """Require a probe gain sweep in a.u.."""

    gain: Annotated[SweepCfg, FieldMeta(label="Gain", unit="a.u.")]


class T1WithToneSweepGainExp(T1WithToneSweepBase[T1WithToneSweepGainCfg]):
    """Measure relaxation versus probe length and probe gain."""

    _scan_field: ClassVar[Literal["gain", "freq"]] = "gain"
    _scan_label: ClassVar[str] = "Probe gain (a.u.)"

    AXES_SPEC: ClassVar[AxesSpec[T1WithToneSweepResult, T1WithToneSweepGainCfg]] = (
        tone_sweep_axes(
            T1WithToneSweepGainCfg,
            tag="singleshot/t1_tone_sweep/gain",
            outer_axis=AxesSpec.Axis("xs", label="Sweep Value", unit="a.u."),
        )
    )

    def _outer_sweep(self, cfg: T1WithToneSweepGainCfg) -> SweepCfg:
        return cfg.gain
