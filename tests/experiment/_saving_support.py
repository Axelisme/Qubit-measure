"""Typed fake acquisition and native figures shared by save contract tests."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, ClassVar

import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.experiment import (
    AxesSpec,
    Axis,
    BaseResult,
    DataMeta,
    Experiment,
    RunSpec,
    ZSpec,
)
from zcu_tools.experiment.context import RunContext


class SavingCfg(ConfigBase):
    """Synthetic gain in volts per unit signal."""

    dev: Mapping[str, str] | None = None
    gain: float = 1.0


@dataclass
class SavingResult(BaseResult):
    """Frequency samples in MHz and the corresponding complex volts."""

    frequency: Annotated[NDArray[np.float64], DataMeta("frequency", unit="MHz")]
    signal: Annotated[
        NDArray[np.complex128], DataMeta("signal", dims=("frequency",), unit="V")
    ]


class SavingCore(Experiment[SavingResult, SavingCfg]):
    """Acquire a typed three-point signal without consulting hardware."""

    AXES_SPEC: ClassVar[AxesSpec[SavingResult, SavingCfg]] = AxesSpec(
        axes=(Axis("frequency", "frequency", "Hz", scale=1e6),),
        z=ZSpec("signal", "signal", "V"),
        result_type=SavingResult,
        cfg_type=SavingCfg,
        tag="test/saving",
    )

    def run(self, config: SavingCfg, *, context: RunContext | None) -> SavingResult:
        """Return deterministic data; None is allowed for this offline fake."""
        return SavingResult(
            frequency=np.array([1000.0, 1001.0, 1002.0]),
            signal=np.asarray(
                np.array([1.0 + 2.0j, 3.0 - 4.0j, 5.0 + 6.0j]) * config.gain,
                dtype=np.complex128,
            ),
        )


class NamedSavingCore(Experiment[SavingResult, SavingCfg]):
    """A second producer using named arrays instead of attached axes."""

    RUN_SPEC: ClassVar[RunSpec[SavingResult, SavingCfg]] = RunSpec(
        tag="test/named-saving", result_type=SavingResult, cfg_type=SavingCfg
    )

    def run(self, config: SavingCfg, *, context: RunContext | None) -> SavingResult:
        return SavingCore().run(config, context=context)


def saving_figure() -> Figure:
    """Build a native figure without a pyplot manager or GUI host."""
    figure = Figure()
    figure.subplots().plot([1.0, 2.0], [3.0, 4.0])
    return figure
