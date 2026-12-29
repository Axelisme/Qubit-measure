"""Named Native arrays for the five-read repeatability model."""

from zcu_tools.analysis.readout_tuning import FIVE_READ_STATISTICS

from zcu_lab.v2.chain.storage import ReadoutChainResult


class FiveReadResult(ReadoutChainResult):
    """The 56 five-read statistics shared by sweeps and automatic tuning."""

    statistic_labels = FIVE_READ_STATISTICS
