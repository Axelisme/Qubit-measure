"""Input checks at the public readout-chain T1 analysis entry point."""

import numpy as np
import pytest
from zcu_tools.analysis.readout_chain_stats import ReadoutChainSums
from zcu_tools.analysis.readout_chain_t1 import (
    ReadoutChainT1Sweep,
    fit_readout_chain_t1,
)


@pytest.mark.parametrize(
    ("waits", "reason"),
    [
        ([-1.0, 2.0, 2.0], "nonnegative"),
        ([0.0, np.inf, 2.0], "finite waits"),
        ([0.0, 1.0, 0.0], "at least two positive waits"),
    ],
)
def test_invalid_waits_report_the_reason(waits: list[float], reason: str) -> None:
    sweep = ReadoutChainT1Sweep(
        np.array(waits, dtype=np.float64),
        ReadoutChainSums(np.zeros((3, 49)), np.full(3, 8), np.full(3, 7)),
    )
    with pytest.raises(ValueError, match=reason):
        fit_readout_chain_t1(sweep)
