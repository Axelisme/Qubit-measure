"""Short CZ amplitude Form that uses the calibrated Xπ pulses and mux readout as saved."""

from typing import Annotated

from pydantic import Field, ValidationError
from zcu_tools.cfg_model import ConfigBase, FieldMeta, Hidden
from zcu_tools.gui.form import FormEnv, FormErrors, FormModel
from zcu_tools.gui.form_adapter import FormContext
from zcu_tools.program.v2 import CZGate, SweepCfg

from zcu_lab.v2.support.measure.cz_gate import captured_cz_gate, cz_scale_range
from zcu_lab.v2.support.measure.paired_qubits import captured_qubits

from .._calibrated_form import (
    CalibratedPairForm,
    PairCalibrations,
    classified_pair_readout,
    pair_relax_delay,
)
from .._readout import MuxResetCfg
from .._target_state import TargetState
from .core import CZAmplitudeCfg


class CZAmplitudeInput(ConfigBase):
    """What the operator chooses for the CZ amplitude scan.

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
            description="Play both CZ pulses together; the scan multiplies both of their gains.",
        ),
    ]
    scale: Annotated[
        SweepCfg,
        FieldMeta(
            label="Common CZ gain multiplier",
            unit="a.u.",
            description="Enter the sweep of the factor on both CZ gains; 0 is no drive and 1 is the gate as entered.",
        ),
    ]
    reps: Annotated[
        int,
        FieldMeta(
            label="Reps",
            unit="count",
            description="Enter shots per multiplier in one round.",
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
    cfg: CZAmplitudeCfg | None = None


def make_form(ctx: FormContext) -> "CZAmplitudeForm":
    """Build the short Form from $qubit1, $qubit2, $mux and $coupler of this capture.

    Gate references $coupler.module.cz, and the multiplier runs from 0 to 1.5, or to
    the point where the larger gain reaches full scale. Without that slot, Gate starts
    as an inline cosine template with each Xπ gain / √2, and both endpoints stay blank.
    Missing or inconsistent bindings raise ValueError. Missing calibrations leave the
    Form open, name the slot and block Run.
    """
    return CZAmplitudeForm(ctx)


class CZAmplitudeForm(CalibratedPairForm[CZAmplitudeInput]):
    """Fill CZAmplitudeCfg from the operator's choices and the calibrations."""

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
            CZAmplitudeInput,
            {
                "cfg": Hidden(),
                "gate": captured_cz_gate(
                    ctx, self._qubits, cosine_fallback=True, gain_from_x180=True
                ),
                "scale": cz_scale_range(ctx, expts=101),
                "reps": 1000,
                "rounds": 10,
                "relax_delay": pair_relax_delay(ctx, self._qubits),
            },
            parameters=ctx.parameters,
            rows=self._calibrations.rows(show_readout_classes=True),
        )

    def to_cfg(self, value: FormModel, env: FormEnv) -> CZAmplitudeInput | FormErrors:
        """Validate the input and add the complete CZAmplitudeCfg to it.

        A missing calibration is reported at its Resolved configuration row.
        """
        inp = super().to_cfg(value, env)
        if isinstance(inp, FormErrors):
            return inp
        errors = self._calibrations.missing(("x180_qubit1", "x180_qubit2"))
        if errors:
            return FormErrors(errors)
        try:
            cfg = CZAmplitudeCfg.model_validate(
                {
                    "reset": inp.reset,
                    "x180_qubit1": self._calibrations.pulses["x180_qubit1"].cfg,
                    "x180_qubit2": self._calibrations.pulses["x180_qubit2"].cfg,
                    "gate": inp.gate,
                    "readout": self._calibrations.readout.cfg,
                    "qubit1_tone": self._qubits.qubit1_tone,
                    "qubit2_tone": self._qubits.qubit2_tone,
                    "target_state": inp.target_state,
                    "scale": inp.scale,
                    "reps": inp.reps,
                    "rounds": inp.rounds,
                    "relax_delay": inp.relax_delay,
                }
            )
        except ValidationError as exc:
            return FormErrors({tuple(e["loc"]): e["msg"] for e in exc.errors()})
        return inp.model_copy(update={"cfg": cfg})
