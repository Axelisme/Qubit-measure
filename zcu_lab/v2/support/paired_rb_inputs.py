"""Shared configuration for the paired RB experiments."""

from __future__ import annotations

from typing import Annotated, Self

from pydantic import Field, field_validator, model_validator
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.program.v2 import CZGate, Pulse
from zcu_tools.program.v2.modules import MuxReadout

from zcu_lab.v2.support.paired_counts import (
    POINT_ALIAS_DESCRIPTION,
    validate_classified_tones,
)
from zcu_lab.v2.support.paired_rb_scheduling import (
    require_cz_corrections,
    validate_x_pulses,
)


class RBScan[ResetT](ConfigBase):
    """What an operator chooses for paired RB: reset, CZ gate, sequences and shots.

    ResetT is the reset type that the experiment accepts; None plays no reset. The gate
    needs both local Z corrections. depth counts random Cliffords, and each seed names
    one random.Random sequence that both arms share. Both lists are sorted without
    duplicates, so a saved cfg matches the data axes. The 31-bit seed bound keeps those
    axes exact. Every sequence, arm and depth gets reps shots in each of the rounds.
    """

    reset: Annotated[
        ResetT | None,
        FieldMeta(
            label="Reset",
            description="Select the preparation module before the sequence; leave blank for no reset.",
        ),
    ] = None
    gate: Annotated[
        CZGate.Cfg,
        FieldMeta(
            label="Gate",
            description="Use a CZ gate with both local Z corrections calibrated.",
        ),
    ]
    depth: Annotated[
        list[Annotated[int, Field(strict=True, ge=0)]],
        FieldMeta(
            label="Random Clifford depths",
            unit="count",
            description="Enter the Clifford counts before recovery; 0 runs recovery and readout without random Cliffords.",
        ),
    ] = Field(default_factory=lambda: [0, 2, 5, 10, 20, 40, 80], min_length=1)
    seed: Annotated[
        list[Annotated[int, Field(strict=True, ge=0, le=2**31 - 1)]],
        FieldMeta(
            label="Sequence seeds",
            description="Enter integer sequence identifiers (0 to 2³¹−1) shared between arms; duplicates do not add sequences.",
        ),
    ] = Field(default_factory=lambda: list(range(20)), min_length=1)
    reps: Annotated[
        int,
        FieldMeta(
            label="Reps",
            unit="count",
            description="Enter the shots per depth in each acquisition round.",
        ),
    ] = Field(gt=0)
    rounds: Annotated[
        int,
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Enter the acquisition rounds to sum for each seed and arm.",
        ),
    ] = Field(default=1, gt=0)
    # ADR-0083: Both RB cfgs leave the first-shot wait to the builder.
    relax_delay: Annotated[
        float,
        FieldMeta(
            label="Relax delay",
            unit="µs",
            decimals=3,
            description="Enter the relaxation wait (µs) after each shot before the next repetition.",
        ),
    ]

    _require_corrections = field_validator("gate")(require_cz_corrections)

    @field_validator("depth", "seed")
    @classmethod
    def sort_unique(cls, values: list[int]) -> list[int]:
        """Return sorted unique values so the saved cfg matches the data axes."""
        return sorted(set(values))


class RBInputs[ResetT](RBScan[ResetT]):
    """RBScan with the calibrated pulses and mux readout that the sequences play.

    The tone indices give the positions of Qubit1 and Qubit2 in the full readout, of
    which only those two tones are played. Each needs a linear, circle or centroid3
    classifier. Each X pulse must use its own qubit's CZ generator. Delays are in µs, pulse
    frequencies in MHz and phases in degrees.
    """

    x90_qubit1: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit1 Xπ/2",
            description="Enter the calibrated Qubit1 Xπ/2 pulse from Rabi for the Clifford rotations.",
        ),
    ]
    x90_qubit2: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit2 Xπ/2",
            description="Enter the calibrated Qubit2 Xπ/2 pulse from Rabi for the Clifford rotations.",
        ),
    ]
    x180_qubit1: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit1 Xπ",
            description="Enter the calibrated Qubit1 Xπ pulse from Rabi for the Clifford rotations.",
        ),
    ]
    x180_qubit2: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit2 Xπ",
            description="Enter the calibrated Qubit2 Xπ pulse from Rabi for the Clifford rotations.",
        ),
    ]
    readout: Annotated[
        MuxReadout.Cfg,
        FieldMeta(
            label="Mux readout",
            description="Enter the calibrated full-group mux readout for state classification. "
            + POINT_ALIAS_DESCRIPTION,
        ),
    ]
    qubit1_tone: Annotated[
        int,
        FieldMeta(
            label="Qubit1 tone index",
            description="Zero-based position in the full mux readout.",
        ),
    ]
    qubit2_tone: Annotated[
        int,
        FieldMeta(
            label="Qubit2 tone index",
            description="Zero-based position in the full mux readout.",
        ),
    ]

    @model_validator(mode="after")
    def validate_sequence_inputs(self) -> Self:
        """Reject invalid tone indices, classifiers, pulse phases and generators."""
        validate_classified_tones(self.readout, self.qubit1_tone, self.qubit2_tone)
        validate_x_pulses(
            (self.x90_qubit1, self.x90_qubit2),
            (self.x180_qubit1, self.x180_qubit2),
            self.gate,
        )
        return self
