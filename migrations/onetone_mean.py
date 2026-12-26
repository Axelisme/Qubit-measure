"""Offline Native declaration for one-tone narrow sweeps saved as mean IQ."""

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray
from zcu_tools.datafile import DataVariable
from zcu_tools.experiment import AxesSpec

from zcu_lab.v2.onetone.freq.core import FreqCfg


@dataclass(frozen=True)
class MeanSpectrum:
    """Paired 1-D frequency samples in MHz and mean complex IQ, without shot statistics."""

    freqs: NDArray[np.float64]
    signals: NDArray[np.complex128]


# Freeze the historical layout independently of the live experiment's declaration.
MEAN_SPEC: Final[AxesSpec[MeanSpectrum, FreqCfg]] = AxesSpec(
    axes=(AxesSpec.Axis("freqs", label="Frequency", unit="Hz", scale=1e6),),
    z=AxesSpec.Z("signals", label="Signal", unit="a.u."),
    result_type=MeanSpectrum,
    cfg_type=FreqCfg,
    cfg_schema_version="3.0",
    tag="onetone/freq",
    data_variable=DataVariable("data"),
)
