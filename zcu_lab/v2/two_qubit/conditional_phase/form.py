"""Short conditional phase Form that uses the calibrated pulses and mux readout as saved."""

from typing import Annotated, Literal

from pydantic import Field, ValidationError
from zcu_tools.cfg_model import ConfigBase, FieldMeta, Hidden
from zcu_tools.gui.form import FormEnv, FormErrors, FormModel
from zcu_tools.gui.form_adapter import FormContext
from zcu_tools.program.v2 import CZGate, SweepCfg

from zcu_lab.v2.support.measure.cz_gate import captured_cz_gate, cz_frequency_range
from zcu_lab.v2.support.measure.paired_qubits import captured_qubits

from .._calibrated_form import (
    CalibratedPairForm,
    PairCalibrations,
    classified_pair_readout,
    pair_relax_delay,
)
from .._readout import MuxResetCfg
from .core import ConditionalPhaseCfg


class ConditionalPhaseInput(ConfigBase):
    """What the operator chooses for conditional phase.

    cfg is not an input: the Form adds the complete experiment settings there
    for Run.
    """

    reset: Annotated[
        MuxResetCfg | None,
        FieldMeta(
            label="Reset",
            description="Select a reset or mux herald played before each shot; leave blank for none.",
        ),
    ] = None
    target: Annotated[
        Literal["qubit1", "qubit2"],
        FieldMeta(
            label="Ramsey target",
            description="Select the qubit that gets both Xπ/2 pulses; the other one is the spectator.",
        ),
    ] = "qubit1"
    gate: Annotated[
        CZGate.Cfg,
        FieldMeta(
            label="Gate",
            description="Play both CZ pulses together; the scan replaces both of their frequencies.",
        ),
    ]
    gate_count: Annotated[
        list[Annotated[int, Field(strict=True, ge=1)]],
        FieldMeta(
            label="CZ gates per shot",
            unit="count",
            description="Enter the numbers of CZ gates to play between the Xπ/2 pulses; include 1, because numbers that share a divisor cannot single out 180°.",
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
            description="Enter shots per sweep point in one round.",
        ),
    ] = Field(gt=0)
    rounds: Annotated[
        int,
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Enter how many times to repeat the scan of each number of CZs.",
        ),
    ] = Field(gt=0)
    relax_delay: Annotated[
        float,
        FieldMeta(
            label="Relaxation wait",
            unit="µs",
            decimals=3,
            description="Enter the wait after each shot.",
        ),
    ]
    cfg: ConditionalPhaseCfg | None = None


def make_form(ctx: FormContext) -> "ConditionalPhaseForm":
    """Build the short Form from $qubit1, $qubit2, $mux and $coupler of this capture.

    Gate references $coupler.module.cz, and the scan reaches 0.5 / gate length to each
    side of its frequency. Without that slot, Gate and both endpoints stay blank.
    Missing or inconsistent bindings raise ValueError. Missing calibrations leave the
    Form open, name the slot and block Run.
    """
    return ConditionalPhaseForm(ctx)


class ConditionalPhaseForm(CalibratedPairForm[ConditionalPhaseInput]):
    """Fill ConditionalPhaseCfg from the operator's choices and the calibrations."""

    def __init__(self, ctx: FormContext) -> None:
        """Resolve the four pulses and the readout once from this capture."""
        if ctx.parameters is None:
            raise ValueError("Open an entry that binds $qubit1, $qubit2 and $mux")
        self._qubits = captured_qubits(ctx, require_coupler=True)
        self._calibrations = PairCalibrations(
            ctx.parameters,
            self._qubits,
            ("x90_qubit1", "x180_qubit1", "x90_qubit2", "x180_qubit2"),
            classified_pair_readout(ctx.parameters, self._qubits),
        )
        super().__init__(
            ConditionalPhaseInput,
            {
                "cfg": Hidden(),
                "gate": captured_cz_gate(ctx, self._qubits, hide_swept_frequency=True),
                "frequency": cz_frequency_range(ctx, cycles=0.5, expts=51),
                "reps": 1000,
                "rounds": 10,
                "relax_delay": pair_relax_delay(ctx, self._qubits),
            },
            parameters=ctx.parameters,
            rows=self._calibrations.rows(show_readout_classes=True),
        )

    def to_cfg(
        self, value: FormModel, env: FormEnv
    ) -> ConditionalPhaseInput | FormErrors:
        """Validate the input and add the complete ConditionalPhaseCfg to it.

        Only the pulses that the chosen target plays are required. A
        missing calibration is reported at its Resolved configuration row.
        """
        inp = super().to_cfg(value, env)
        if isinstance(inp, FormErrors):
            return inp
        played = (
            ("x90_qubit1", "x180_qubit2")
            if inp.target == "qubit1"
            else ("x90_qubit2", "x180_qubit1")
        )
        errors = self._calibrations.missing(played)
        if errors:
            return FormErrors(errors)
        try:
            cfg = ConditionalPhaseCfg.model_validate(
                {
                    **{name: self._calibrations.pulses[name].cfg for name in played},
                    "reset": inp.reset,
                    "gate": inp.gate,
                    "readout": self._calibrations.readout.cfg,
                    "qubit1_tone": self._qubits.qubit1_tone,
                    "qubit2_tone": self._qubits.qubit2_tone,
                    "target": inp.target,
                    "gate_count": inp.gate_count,
                    "frequency": inp.frequency,
                    "reps": inp.reps,
                    "rounds": inp.rounds,
                    "relax_delay": inp.relax_delay,
                }
            )
        except ValidationError as exc:
            return FormErrors({tuple(e["loc"]): e["msg"] for e in exc.errors()})
        return inp.model_copy(update={"cfg": cfg})
