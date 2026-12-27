"""Short Local Z Form that uses the calibrated pulses and mux readout as saved."""

from typing import Annotated

from pydantic import Field, ValidationError
from zcu_tools.cfg_model import ConfigBase, FieldMeta, Hidden
from zcu_tools.gui.form import FormEnv, FormErrors, FormModel
from zcu_tools.gui.form_adapter import FormContext
from zcu_tools.program.v2 import CZGate

from zcu_lab.v2.support.measure.cz_gate import captured_cz_gate
from zcu_lab.v2.support.measure.paired_qubits import captured_qubits

from .._calibrated_form import (
    CalibratedPairForm,
    PairCalibrations,
    PairPulse,
    classified_pair_readout,
    pair_relax_delay,
)
from .._readout import MuxResetCfg
from .core import LocalZCfg

_PLAYED: tuple[PairPulse, ...] = ("x90_qubit1", "x90_qubit2")


class LocalZInput(ConfigBase):
    """What the operator chooses for Local Z.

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
    gate: Annotated[
        CZGate.Cfg,
        FieldMeta(
            label="Gate",
            description="Play both CZ pulses together; the gate's saved local Z corrections are not applied.",
        ),
    ]
    gate_count: Annotated[
        list[Annotated[int, Field(strict=True, ge=0)]],
        FieldMeta(
            label="CZ gates per shot",
            unit="count",
            description="Enter three or more numbers of CZ gates in steps of one, such as 0, 1, 2, 3, 4.",
        ),
    ] = Field(default_factory=lambda: [0, 1, 2, 3, 4], min_length=3)
    reps: Annotated[
        int,
        FieldMeta(
            label="Reps",
            unit="count",
            description="Enter shots per number of CZs and projection in one round.",
        ),
    ] = Field(gt=0)
    rounds: Annotated[
        int,
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Enter how many times to repeat each number of CZs.",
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
    cfg: LocalZCfg | None = None


def make_form(ctx: FormContext) -> "LocalZForm":
    """Build the short Form from $qubit1, $qubit2, $mux and $coupler of this capture.

    Gate references $coupler.module.cz and stays blank without that slot. Missing or
    inconsistent bindings raise ValueError. Missing calibrations leave the Form open,
    name the slot and block Run.
    """
    return LocalZForm(ctx)


class LocalZForm(CalibratedPairForm[LocalZInput]):
    """Fill LocalZCfg from the operator's choices and the calibrations."""

    def __init__(self, ctx: FormContext) -> None:
        """Resolve the played pulses and the readout once from this capture."""
        if ctx.parameters is None:
            raise ValueError("Open an entry that binds $qubit1, $qubit2 and $mux")
        self._qubits = captured_qubits(ctx, require_coupler=True)
        self._calibrations = PairCalibrations(
            ctx.parameters,
            self._qubits,
            _PLAYED,
            classified_pair_readout(ctx.parameters, self._qubits),
        )
        super().__init__(
            LocalZInput,
            {
                "cfg": Hidden(),
                "gate": captured_cz_gate(ctx, self._qubits),
                "reps": 1000,
                "rounds": 10,
                "relax_delay": pair_relax_delay(ctx, self._qubits),
            },
            parameters=ctx.parameters,
            rows=self._calibrations.rows(show_readout_classes=True),
        )

    def to_cfg(self, value: FormModel, env: FormEnv) -> LocalZInput | FormErrors:
        """Validate the input and add the complete LocalZCfg to it.

        Every calibrated pulse shown is required. A missing calibration is reported
        at its Resolved configuration row.
        """
        inp = super().to_cfg(value, env)
        if isinstance(inp, FormErrors):
            return inp
        errors = self._calibrations.missing(_PLAYED)
        if errors:
            return FormErrors(errors)
        try:
            cfg = LocalZCfg.model_validate(
                {
                    **{name: self._calibrations.pulses[name].cfg for name in _PLAYED},
                    "reset": inp.reset,
                    "gate": inp.gate,
                    "readout": self._calibrations.readout.cfg,
                    "qubit1_tone": self._qubits.qubit1_tone,
                    "qubit2_tone": self._qubits.qubit2_tone,
                    "gate_count": inp.gate_count,
                    "reps": inp.reps,
                    "rounds": inp.rounds,
                    "relax_delay": inp.relax_delay,
                }
            )
        except ValidationError as exc:
            return FormErrors({tuple(e["loc"]): e["msg"] for e in exc.errors()})
        return inp.model_copy(update={"cfg": cfg})
