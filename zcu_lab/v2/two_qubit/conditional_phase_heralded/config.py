"""Settings of heralded conditional phase."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.program.v2 import CZGate, Pulse, Reset, SweepCfg
from zcu_tools.program.v2.modules import MuxReadout

from zcu_lab.v2.support.paired_counts import validate_qubit_tones

from .._conditional_phase import validate_scan


class ConditionalPhaseHeraldedCfg(ConfigBase):
    """Optional reset, herald and X mask, then a Ramsey sequence around n CZ gates.

    The herald and the final readout are the same module, whose post_delay is the
    wait before the mask. The scan replaces the frequency of both CZ pulses with one
    common value in MHz. The tone indices address the full readout, of which only
    those two tones are played. Qubit1/Qubit2 require circle classifiers with radii
    from GE Post. Reset takes ordinary modules, not a herald filter. The spectator's
    Xπ/2 is not played, so it may be None.
    """

    reset: Annotated[
        Reset.Cfg | None,
        FieldMeta(
            label="Reset",
            description="Select an ordinary reset before the herald; leave blank to omit it.",
        ),
    ] = None
    x180_qubit1: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit1 Xπ",
            description="Rabi-calibrated Qubit1 flip for the X mask.",
        ),
    ]
    x180_qubit2: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit2 Xπ",
            description="Rabi-calibrated Qubit2 flip for the X mask.",
        ),
    ]
    x90_qubit1: Annotated[
        Pulse.Cfg | None,
        FieldMeta(
            label="Qubit1 Xπ/2",
            description="Rabi-calibrated Ramsey pulse when Qubit1 is the target.",
        ),
    ] = None
    x90_qubit2: Annotated[
        Pulse.Cfg | None,
        FieldMeta(
            label="Qubit2 Xπ/2",
            description="Rabi-calibrated Ramsey pulse when Qubit2 is the target.",
        ),
    ] = None
    gate: Annotated[
        CZGate.Cfg,
        FieldMeta(
            label="Gate",
            description="Play both CZ pulses together for each gate between the Xπ/2 pulses.",
        ),
    ]
    readout: Annotated[
        MuxReadout.Cfg,
        FieldMeta(
            label="Mux readout",
            description="Enter the full mux module used for the herald and the final readout, with GE Post circle radii for both qubits.",
        ),
    ]
    qubit1_tone: Annotated[
        int,
        FieldMeta(
            label="Qubit1 tone index",
            description="Zero-based Qubit1 position in the full mux readout.",
        ),
    ]
    qubit2_tone: Annotated[
        int,
        FieldMeta(
            label="Qubit2 tone index",
            description="Zero-based Qubit2 position in the full mux readout.",
        ),
    ]
    target: Annotated[
        Literal["qubit1", "qubit2"],
        FieldMeta(
            label="Ramsey target",
            description="Select the qubit that gets both Xπ/2 pulses; the other one is the spectator.",
        ),
    ] = "qubit1"
    gate_count: Annotated[
        list[Annotated[int, Field(strict=True, ge=1)]],
        FieldMeta(
            label="CZ gates per shot",
            unit="count",
            description="Enter the numbers of CZ gates to play between the Xπ/2 pulses.",
        ),
    ] = Field(default_factory=lambda: [1, 2, 4], min_length=2)
    frequency: Annotated[
        SweepCfg,
        FieldMeta(
            label="Common CZ drive frequency",
            unit="MHz",
            description="Enter the RF sweep that both CZ pulses follow.",
        ),
    ]
    reps: Annotated[
        int,
        FieldMeta(
            label="Reps",
            unit="count",
            description="Enter attempted shots per sweep point and X mask in one round.",
        ),
    ] = Field(gt=0)
    rounds: Annotated[
        int,
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Enter how many times to repeat the scan of each number of CZs.",
        ),
    ] = Field(default=1, gt=0)
    relax_delay: Annotated[
        float,
        FieldMeta(
            label="Relaxation wait",
            unit="µs",
            decimals=3,
            description="Enter the wait after each shot before the next herald.",
        ),
    ]

    @model_validator(mode="after")
    def validate_pair(self) -> Self:
        """Require both tones, the target's Xπ/2 and a usable scan."""
        validate_qubit_tones(self.readout, self.qubit1_tone, self.qubit2_tone)
        half_pi = self.target_half_pi()
        validate_scan(
            self.gate,
            (
                ("qubit1", self.x180_qubit1),
                ("qubit2", self.x180_qubit2),
                (self.target, half_pi),
            ),
            half_pi,
            self.frequency,
            self.gate_count,
        )
        return self

    def target_half_pi(self) -> Pulse.Cfg:
        """Return the target's Xπ/2, or raise ValueError if it is missing."""
        half_pi = self.x90_qubit1 if self.target == "qubit1" else self.x90_qubit2
        if half_pi is None:
            raise ValueError(f"{self.target.capitalize()} Xπ/2 is missing")
        return half_pi
