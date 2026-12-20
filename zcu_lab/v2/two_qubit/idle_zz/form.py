"""Short idle ZZ Form that uses the calibrated pulses and mux readout as they are."""

from typing import Annotated, Literal

from pydantic import Field, ValidationError
from zcu_tools.cfg_model import ConfigBase, FieldMeta, Hidden, Range
from zcu_tools.gui.form import FormEnv, FormErrors, FormModel, FormPath
from zcu_tools.gui.form_adapter import FormContext
from zcu_tools.gui.session.parameters import DocumentSetCapture
from zcu_tools.program.v2 import SweepCfg

from zcu_lab.v2.support.measure.paired_qubits import CapturedQubits, captured_qubits

from .._calibrated_form import (
    CalibratedPairForm,
    ResolvedRow,
    calibrated_pulse,
    calibrated_readout,
    tone_text,
)
from .._readout import MuxResetCfg
from .core import IdleZZCfg

# IdleZZCfg field: operator label and calibration slot.
_PULSES = {
    "x90_qubit1": ("Qubit1 Xπ/2", "$qubit1.module.x90"),
    "x180_qubit1": ("Qubit1 Xπ", "$qubit1.module.x180"),
    "x90_qubit2": ("Qubit2 Xπ/2", "$qubit2.module.x90"),
    "x180_qubit2": ("Qubit2 Xπ", "$qubit2.module.x180"),
}


class IdleZZInput(ConfigBase):
    """What the operator chooses for idle ZZ.

    detune_ratio / delay.step gives the detuning in MHz. cfg is not an input:
    the Form adds the complete experiment settings there for Run.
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
            description="Select the qubit that gets both π/2 pulses; the other one is the spectator.",
        ),
    ] = "qubit1"
    delay: Annotated[
        SweepCfg,
        FieldMeta(
            label="Delay",
            unit="µs",
            description="Sweep the wait between the target's two π/2 pulses.",
        ),
    ]
    detune_ratio: Annotated[
        float,
        Field(allow_inf_nan=False),
        FieldMeta(
            label="Detune ratio (fringes/step)",
            description="Enter the number of fringes per delay step for the final-pulse phase ramp.",
            decimals=3,
        ),
    ] = 0.05
    reps: Annotated[
        int,
        FieldMeta(
            label="Reps",
            unit="count",
            description="Enter shots per delay and spectator branch in one round.",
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
    cfg: IdleZZCfg | None = None


def make_form(ctx: FormContext) -> "IdleZZForm":
    """Build the short Form from $qubit1, $qubit2 and $mux of this capture.

    Missing or inconsistent bindings raise ValueError. Missing calibrations
    leave the Form open, name the slot and block Run. No $coupler is needed.
    """
    if ctx.parameters is None:
        raise ValueError("Open an entry that binds $qubit1, $qubit2 and $mux")
    return IdleZZForm(ctx.parameters, captured_qubits(ctx))


class IdleZZForm(CalibratedPairForm[IdleZZInput]):
    """Fill IdleZZCfg from the operator's choices and the captured calibrations."""

    def __init__(self, parameters: DocumentSetCapture, qubits: CapturedQubits) -> None:
        """Resolve the four pulses and the readout once from this capture."""
        self._qubits = qubits
        self._readout = calibrated_readout(parameters, qubits)
        self._pulses = {
            name: calibrated_pulse(parameters, slot)
            for name, (_, slot) in _PULSES.items()
        }
        readout = self._readout.cfg
        rows = {
            "qubit1": ResolvedRow(
                "Qubit1", tone_text(qubits.qubit1, readout, qubits.qubit1_tone)
            ),
            "qubit2": ResolvedRow(
                "Qubit2", tone_text(qubits.qubit2, readout, qubits.qubit2_tone)
            ),
            **{
                name: ResolvedRow(label, self._pulses[name].text)
                for name, (label, _) in _PULSES.items()
            },
            "readout": ResolvedRow("Mux readout", self._readout.text),
        }
        super().__init__(
            IdleZZInput,
            {
                "cfg": Hidden(),
                "delay": Range(0, 10, expts=101),
                "reps": 1000,
                "rounds": 10,
                "relax_delay": 1.0,
            },
            parameters=parameters,
            rows=rows,
        )

    def to_cfg(self, value: FormModel, env: FormEnv) -> IdleZZInput | FormErrors:
        """Validate the input and add the complete IdleZZCfg to it.

        Only the pulses that the chosen target plays are required. A missing
        calibration is reported at its Resolved configuration row.
        """
        inp = super().to_cfg(value, env)
        if isinstance(inp, FormErrors):
            return inp
        played = (
            ("x90_qubit1", "x180_qubit2")
            if inp.target == "qubit1"
            else ("x90_qubit2", "x180_qubit1")
        )
        pulses = {name: self._pulses[name].cfg for name in played}
        errors: dict[FormPath, str] = {
            (name,): f"{_PULSES[name][0]}: {self._pulses[name].text}"
            for name, pulse in pulses.items()
            if pulse is None
        }
        if self._readout.cfg is None:
            errors[("readout",)] = f"Mux readout: {self._readout.text}"
        if inp.delay.step == 0:
            errors[("delay",)] = "Delay needs at least two different points"
        if errors:
            return FormErrors(errors)
        try:
            cfg = IdleZZCfg.model_validate(
                {
                    **pulses,
                    "reset": inp.reset,
                    "readout": self._readout.cfg,
                    "qubit1_tone": self._qubits.qubit1_tone,
                    "qubit2_tone": self._qubits.qubit2_tone,
                    "target": inp.target,
                    "delay": inp.delay,
                    "detune": inp.detune_ratio / inp.delay.step,
                    "reps": inp.reps,
                    "rounds": inp.rounds,
                    "relax_delay": inp.relax_delay,
                }
            )
        except ValidationError as exc:
            return FormErrors({tuple(e["loc"]): e["msg"] for e in exc.errors()})
        return inp.model_copy(update={"cfg": cfg})
