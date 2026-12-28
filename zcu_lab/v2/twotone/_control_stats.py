"""Same-shot IQ statistics for the single-readout pulse controls."""

from zcu_tools.program.v2.read_axes import IQ, ProductSums


class ControlReadoutStats(ProductSums):
    """Second-order sums after QICK offset correction on the readout."""

    iq = IQ("readout")
