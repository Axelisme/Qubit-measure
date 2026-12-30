"""Native 3 Amp Rabi declaration and the one-shot stand-in for mean-only runs."""

import numpy as np
from numpy.typing import NDArray
from zcu_tools.datafile import DataVariable, JsonObject

from migrations.iq_native import moments_variable, restore_iq
from migrations.native import (
    GroupedAxesSpec,
    GroupedLoadData,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
)
from zcu_lab.v2.twotone.rabi.amp_rabi.core import (
    AmpRabiResult,
    AmpRabiStats,
)

# Stored with every run whose sums come from one_shot_sums.
ONE_SHOT_NOTE: JsonObject = {
    "placeholder_shot_count": 1,
    "note": (
        "The major 3 file stored only the mean IQ. Each measured gain is written "
        "as one shot at that mean. The count and second moments were not measured."
    ),
}


def one_shot_sums(mean: NDArray[np.complex128]) -> NDArray[np.float64]:
    """Return IQ sums of one shot at each mean, on a new last axis of length 6.

    The columns are 1, I, Q, I², IQ and Q². The mean reads back unchanged and
    its SEM is undefined. A mean that is not finite gives an all-NaN row.
    """
    i, q = mean.real, mean.imag
    sums = np.stack([np.ones_like(i), i, q, i * i, i * q, q * q], axis=-1)
    sums[~np.isfinite(mean)] = np.nan
    return sums


def _restore(data: GroupedLoadData) -> AmpRabiResult:
    mean = data.variable("data")
    moments = data.variables.get(DataVariable("iq_moments"))
    _, stats = restore_iq(mean, moments, AmpRabiStats)
    if stats is None:
        stats = AmpRabiStats(one_shot_sums(mean.z))
    # The writer computed the mean from these sums, so only rounding may differ.
    elif not np.allclose(mean.z, stats.iq.mean, rtol=1e-9, atol=0, equal_nan=True):
        raise ValueError("/vars/data: does not match the mean of /vars/iq_moments")
    return AmpRabiResult(amps=mean.axes[0], stats=stats)


AMP_RABI_V3 = GroupedAxesSpec(
    variables=(
        VariableSpec(
            "data",
            (VariableAxisSpec(field_name="amps", label="Gain", unit=""),),
            VariableZSpec("signals", label="Signal", unit="a.u.", dtype=np.complex128),
        ),
        moments_variable((VariableAxisSpec(field_name="amps", label="Gain", unit=""),)),
    ),
    result_type=AmpRabiResult,
    tag="twotone/ge/rabi_gain",
    result_builder=_restore,
    result_validator=AmpRabiResult.validate,
)
