"""Gain variant of the T1WithToneSweep experiment."""

from typing import ClassVar

from zcu_tools.experiment import AxesSpec

from .core import T1WithToneSweepBase, T1WithToneSweepResult, tone_sweep_axes
from .core import T1WithToneSweepCfg as _SharedCfg


# The class name is persisted in docs/cfg; the tag distinguishes the variants.
class T1WithToneSweepCfg(_SharedCfg):
    """Require a probe gain sweep and leave freq unset."""

    _sweep = "gain"


class T1WithToneSweepGainExp(T1WithToneSweepBase[T1WithToneSweepCfg]):
    """Measure relaxation versus probe length and probe gain."""

    AXES_SPEC: ClassVar[AxesSpec[T1WithToneSweepResult, T1WithToneSweepCfg]] = (
        tone_sweep_axes(T1WithToneSweepCfg, tag="singleshot/t1_tone_sweep/gain")
    )
