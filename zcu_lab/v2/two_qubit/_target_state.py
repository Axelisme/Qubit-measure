"""Target state of the two-line drive and the readout pair that shows its return."""

from typing import Literal

TargetState = Literal["gg", "ge", "eg", "ee"]
"""State of Qubit1, then Qubit2, before the two-line drive."""


def return_outcome(target: TargetState) -> tuple[int, int]:
    """Return the terminal Qubit1 and Qubit2 class if the drive leaves target alone.

    The double Xπ before the readout exchanges g (0) and e (1) on both qubits.
    """
    return int(target[0] == "g"), int(target[1] == "g")
