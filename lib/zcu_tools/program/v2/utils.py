from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Literal, Protocol, TypeGuard

import numpy as np
from numpy.typing import NDArray
from qick import QickConfig
from qick.asm_v2 import QickParam, QickSweep1D

from .sweep import SweepCfg

logger = logging.getLogger(__name__)

_UINT32_MODULUS = 2**32
FrequencyWordKind = Literal["gen", "ro"]


class QickParamLike(Protocol):
    start: float
    spans: Mapping[str, float]

    def is_sweep(self) -> bool: ...

    def minval(self) -> float: ...

    def maxval(self) -> float: ...

    def to_array(
        self, loop_counts: Mapping[str, int], *, all_loops: bool = False
    ) -> object: ...


def is_qick_param(value: object) -> TypeGuard[QickParamLike]:
    return isinstance(value, QickParam)


def sweep2param(name: str, sweep: SweepCfg) -> QickParam:
    """
    Convert formatted sweep dictionary to a QickSweep1D parameter.

    This function creates a QickSweep1D parameter from a formatted sweep dictionary,
    which is used in Qick v2 assembly programming.

    Args:
        name: Name of the sweep parameter
        sweep: Dictionary containing 'start' and 'stop' values for the sweep

    Returns:
        QickSweep1D: Qick v2 sweep parameter object
    """

    # convert formatted sweep to qick v2 sweep param
    return QickSweep1D(name, sweep.start, sweep.stop)


def param2str(param: float | QickParam) -> str:
    """Convert a parameter to a string."""
    if isinstance(param, QickParam):
        if not is_qick_param(param):
            raise TypeError(
                f"unsupported QickParam implementation: {type(param).__name__}"
            )
        if param.is_sweep():
            return f"sweep({param.minval():.3f}, {param.maxval():.3f})"
        return f"{param.start:.3f}"
    return f"{float(param):.3f}"


def generator_frequencies_from_words(
    soccfg: QickConfig,
    words: NDArray[np.int64],
    *,
    gen_ch: int,
    rounded_mixer_mhz: float,
    absolute_freqs: bool,
) -> NDArray[np.float64]:
    """Decode final generator DDS words with already resolved mixer state.

    words contains signed or unsigned 32-bit patterns of arbitrary array shape.
    gen_ch indexes the resolved board config. rounded_mixer_mhz is the compiled
    physical mixer frequency, not an author input to be rounded again.
    absolute_freqs applies QICK's mixer-based absolute-frequency convention.
    Return same-shaped MHz values without changing words or configuration.
    """
    raw = words % _UINT32_MODULUS
    if absolute_freqs and soccfg["gens"][gen_ch]["has_mixer"]:
        modulus = 1 << int(soccfg["gens"][gen_ch]["b_dds"])
        raw = (raw + modulus // 2) % modulus - modulus // 2
    dds = np.asarray(soccfg.reg2freq(raw, gen_ch=gen_ch), dtype=np.float64)
    return dds + rounded_mixer_mhz if absolute_freqs else dds


def readout_frequencies_from_words(
    soccfg: QickConfig,
    words: NDArray[np.int64],
    *,
    ro_ch: int,
    reference_freq_mhz: NDArray[np.float64],
    flip_downconversion: bool,
) -> NDArray[np.float64]:
    """Decode final ADC DDS words at the nearest explicit physical MHz reference.

    words already include QICK mixer correction and downconversion sign. The
    reference must be finite, same-shaped, and within half an ADC DDS period of
    the intended carrier. Alias selection belongs to the caller; this function
    does not discover a pulse or infer a physical route. Invalid shape raises
    ValueError. Return an owned same-shaped MHz array.
    """
    if words.shape != reference_freq_mhz.shape or not np.all(
        np.isfinite(reference_freq_mhz)
    ):
        raise ValueError(
            "readout frequency words require finite same-shaped reference_freq_mhz"
        )
    raw = (-words if flip_downconversion else words) % _UINT32_MODULUS
    alias = np.asarray(soccfg.reg2freq_adc(raw, ro_ch=ro_ch), dtype=np.float64)
    period = float(soccfg["readouts"][ro_ch]["f_dds"])
    return alias + np.rint((reference_freq_mhz - alias) / period) * period
