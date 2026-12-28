"""Short constructive phase Form that uses the calibrated Xπ pulses and mux readout as saved."""

from typing import Annotated

from pydantic import Field, ValidationError
from zcu_tools.cfg_model import ConfigBase, FieldMeta, Hidden, Range
from zcu_tools.gui.form import FormEnv, FormErrors, FormModel
from zcu_tools.gui.form_adapter import FormContext
from zcu_tools.program.v2 import CZGate, SweepCfg

from zcu_lab.v2.support.measure.cz_gate import (
    captured_cz_gate,
    cz_drive_frequency,
    cz_duration_range,
)
from zcu_lab.v2.support.measure.paired_qubits import captured_qubits

from .._calibrated_form import (
    CalibratedPairForm,
    PairCalibrations,
    classified_pair_readout,
    pair_relax_delay,
)
from .._readout import MuxResetCfg
from .._target_state import TargetState
from .core import ConstructivePhaseCfg


class ConstructivePhaseInput(ConfigBase):
    """What the operator chooses for constructive phase.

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
    target_state: Annotated[
        TargetState,
        FieldMeta(
            label="Target state",
            description="Select the state of Qubit1, then Qubit2, whose transition the CZ should drive.",
        ),
    ] = "ee"
    gate: Annotated[
        CZGate.Cfg,
        FieldMeta(
            label="Gate",
            description="Play both CZ pulses together; the scan replaces their lengths and the Qubit2 phase.",
        ),
    ]
    drive_frequency: Annotated[
        float,
        FieldMeta(
            label="CZ drive frequency",
            unit="MHz",
            decimals=4,
            description="Enter the RF of both CZ pulses; it replaces the one in the gate.",
        ),
    ]
    relative_phase: Annotated[
        SweepCfg,
        FieldMeta(
            label="Qubit2 relative to Qubit1 drive phase",
            unit="deg",
            description="Enter the sweep of Qubit2's drive phase minus Qubit1's.",
        ),
    ]
    duration: Annotated[
        SweepCfg,
        FieldMeta(
            label="Common waveform envelope duration",
            unit="µs",
            description="Enter the sweep of both drives' total envelope length, including any rise and fall.",
        ),
    ]
    reps: Annotated[
        int,
        FieldMeta(
            label="Reps",
            unit="count",
            description="Enter shots per phase and duration in one round.",
        ),
    ] = Field(gt=0)
    rounds: Annotated[
        int,
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Enter how many times to repeat the whole scan.",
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
    cfg: ConstructivePhaseCfg | None = None


def make_form(ctx: FormContext) -> "ConstructivePhaseForm":
    """Build the short Form from $qubit1, $qubit2, $mux and $coupler of this capture.

    Gate references $coupler.module.cz, and the duration sweep covers three times
    its length. Without that slot, Gate starts as an inline cosine template with
    each Xπ gain / √2, and the duration endpoints stay blank. Missing or
    inconsistent bindings raise ValueError. Missing calibrations leave the Form
    open, name the slot and block Run.
    """
    return ConstructivePhaseForm(ctx)


class ConstructivePhaseForm(CalibratedPairForm[ConstructivePhaseInput]):
    """Fill ConstructivePhaseCfg from the operator's choices and the calibrations."""

    def __init__(self, ctx: FormContext) -> None:
        """Resolve both Xπ pulses and the readout once from this capture."""
        if ctx.parameters is None:
            raise ValueError("Open an entry that binds $qubit1, $qubit2 and $mux")
        # Writeback saves the gate on the coupler, so it must be bound.
        self._qubits = captured_qubits(ctx, require_coupler=True)
        self._calibrations = PairCalibrations(
            ctx.parameters,
            self._qubits,
            ("x180_qubit1", "x180_qubit2"),
            classified_pair_readout(ctx.parameters, self._qubits),
        )
        super().__init__(
            ConstructivePhaseInput,
            {
                "cfg": Hidden(),
                "gate": captured_cz_gate(
                    ctx,
                    self._qubits,
                    cosine_fallback=True,
                    hide_swept_frequency=True,
                    gain_from_x180=True,
                ),
                "drive_frequency": cz_drive_frequency(ctx),
                "relative_phase": Range(-180.0, 180.0, expts=51),
                "duration": cz_duration_range(ctx, expts=101),
                "reps": 1000,
                "rounds": 10,
                "relax_delay": pair_relax_delay(ctx, self._qubits),
            },
            parameters=ctx.parameters,
            rows=self._calibrations.rows(show_readout_classes=True),
        )

    def to_cfg(
        self, value: FormModel, env: FormEnv
    ) -> ConstructivePhaseInput | FormErrors:
        """Validate the input and add the complete ConstructivePhaseCfg to it.

        A missing calibration is reported at its Resolved configuration row.
        """
        inp = super().to_cfg(value, env)
        if isinstance(inp, FormErrors):
            return inp
        errors = self._calibrations.missing(("x180_qubit1", "x180_qubit2"))
        if errors:
            return FormErrors(errors)
        try:
            cfg = ConstructivePhaseCfg.model_validate(
                {
                    "reset": inp.reset,
                    "x180_qubit1": self._calibrations.pulses["x180_qubit1"].cfg,
                    "x180_qubit2": self._calibrations.pulses["x180_qubit2"].cfg,
                    "gate": inp.gate.with_updates(
                        pulse_qubit1={"freq": inp.drive_frequency},
                        pulse_qubit2={"freq": inp.drive_frequency},
                    ),
                    "readout": self._calibrations.readout.cfg,
                    "qubit1_tone": self._qubits.qubit1_tone,
                    "qubit2_tone": self._qubits.qubit2_tone,
                    "target_state": inp.target_state,
                    "relative_phase": inp.relative_phase,
                    "duration": inp.duration,
                    "reps": inp.reps,
                    "rounds": inp.rounds,
                    "relax_delay": inp.relax_delay,
                }
            )
        except ValidationError as exc:
            return FormErrors({tuple(e["loc"]): e["msg"] for e in exc.errors()})
        return inp.model_copy(update={"cfg": cfg})
