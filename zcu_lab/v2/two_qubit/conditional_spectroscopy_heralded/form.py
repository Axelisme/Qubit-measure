"""Short heralded conditional spectroscopy Form that uses the calibrated Xπ pulses and mux readout as saved."""

from typing import Annotated

from pydantic import Field, ValidationError
from zcu_tools.cfg_model import ConfigBase, FieldMeta, Hidden
from zcu_tools.gui.form import FormEnv, FormErrors, FormModel
from zcu_tools.gui.form_adapter import FormContext
from zcu_tools.program.v2 import CZGate, Reset, SweepCfg

from zcu_lab.v2.support.measure.cz_gate import (
    captured_cz_gate,
    cz_probe_frequency_range,
    cz_probe_gain_scale,
    scale_cz_gains,
)
from zcu_lab.v2.support.measure.paired_qubits import captured_qubits

from .._calibrated_form import (
    CalibratedPairForm,
    PairCalibrations,
    classified_pair_readout,
)
from .core import HeraldedSpectroscopyCfg


class HeraldedSpectroscopyInput(ConfigBase):
    """What the operator chooses for heralded conditional spectroscopy.

    cfg is not an input: the Form adds the complete experiment settings there
    for Run.
    """

    reset: Annotated[
        Reset.Cfg | None,
        FieldMeta(
            label="Reset",
            description="Select an ordinary reset played before the herald; leave blank for none.",
        ),
    ] = None
    gate: Annotated[
        CZGate.Cfg,
        FieldMeta(
            label="Gate",
            description="Play both CZ pulses as the probe; the scan replaces their RF.",
        ),
    ]
    gain_scale: Annotated[
        float,
        FieldMeta(
            label="Gain scale",
            description="Multiply both CZ gains by this factor for the probe; 1 plays the gate as saved.",
        ),
    ] = Field(gt=0)
    frequency: Annotated[
        SweepCfg,
        FieldMeta(
            label="Common probe RF frequency",
            unit="MHz",
            description="Enter the RF sweep that both probe pulses follow.",
        ),
    ]
    reps: Annotated[
        int,
        FieldMeta(
            label="Reps",
            unit="count",
            description="Enter shots per frequency and X mask in one round.",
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
    cfg: HeraldedSpectroscopyCfg | None = None


def make_form(ctx: FormContext) -> "HeraldedSpectroscopyForm":
    """Build the short Form from $qubit1, $qubit2 and $mux of this capture.

    Gate references $coupler.module.cz. Without that slot or a coupler binding
    it starts as an inline cosine template on both qubits' wiring. Missing or
    inconsistent qubit and mux bindings raise ValueError. Missing calibrations
    leave the Form open, name the slot and block Run.
    """
    return HeraldedSpectroscopyForm(ctx)


class HeraldedSpectroscopyForm(CalibratedPairForm[HeraldedSpectroscopyInput]):
    """Fill HeraldedSpectroscopyCfg from the operator's choices and the calibrations."""

    def __init__(self, ctx: FormContext) -> None:
        """Resolve both Xπ pulses and the readout once from this capture."""
        if ctx.parameters is None:
            raise ValueError("Open an entry that binds $qubit1, $qubit2 and $mux")
        self._qubits = captured_qubits(ctx)
        self._calibrations = PairCalibrations(
            ctx.parameters,
            self._qubits,
            ("x180_qubit1", "x180_qubit2"),
            classified_pair_readout(ctx.parameters, self._qubits),
        )
        super().__init__(
            HeraldedSpectroscopyInput,
            {
                "cfg": Hidden(),
                "gate": captured_cz_gate(
                    ctx, self._qubits, cosine_fallback=True, hide_swept_frequency=True
                ),
                "gain_scale": cz_probe_gain_scale(ctx),
                "frequency": cz_probe_frequency_range(ctx, halfwidth=200, expts=801),
                "reps": 1000,
                "rounds": 10,
                "relax_delay": 1.0,
            },
            parameters=ctx.parameters,
            rows=self._calibrations.rows(show_readout_classes=True),
        )

    def to_cfg(
        self, value: FormModel, env: FormEnv
    ) -> HeraldedSpectroscopyInput | FormErrors:
        """Validate the input and add the complete HeraldedSpectroscopyCfg to it.

        A missing calibration is reported at its Resolved configuration row.
        """
        inp = super().to_cfg(value, env)
        if isinstance(inp, FormErrors):
            return inp
        errors = self._calibrations.missing(("x180_qubit1", "x180_qubit2"))
        if errors:
            return FormErrors(errors)
        try:
            cfg = HeraldedSpectroscopyCfg.model_validate(
                {
                    "reset": inp.reset,
                    "x180_qubit1": self._calibrations.pulses["x180_qubit1"].cfg,
                    "x180_qubit2": self._calibrations.pulses["x180_qubit2"].cfg,
                    "gate": scale_cz_gains(inp.gate, inp.gain_scale),
                    "readout": self._calibrations.readout.cfg,
                    "qubit1_tone": self._qubits.qubit1_tone,
                    "qubit2_tone": self._qubits.qubit2_tone,
                    "frequency": inp.frequency,
                    "reps": inp.reps,
                    "rounds": inp.rounds,
                    "relax_delay": inp.relax_delay,
                }
            )
        except ValidationError as exc:
            return FormErrors({tuple(e["loc"]): e["msg"] for e in exc.errors()})
        return inp.model_copy(update={"cfg": cfg})
