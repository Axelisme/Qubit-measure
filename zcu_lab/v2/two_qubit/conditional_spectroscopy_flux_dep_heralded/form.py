"""Short heralded conditional spectroscopy Form with a coupler bias scan from its calibration."""

from typing import Annotated, Literal

from pydantic import Field, JsonValue, ValidationError
from zcu_tools.cfg_model import ConfigBase, DeviceName, FieldMeta, Hidden, Range
from zcu_tools.gui.form import FormEnv, FormErrors, FormModel
from zcu_tools.gui.form_adapter import FormContext
from zcu_tools.program.v2 import CZGate, Reset, SweepCfg

from zcu_lab.v2.support.measure.cz_gate import (
    captured_cz_gate,
    cz_probe_gain_scale,
    scale_cz_gains,
)
from zcu_lab.v2.support.measure.flux_defaults import qubit_flux_initial_values
from zcu_lab.v2.support.measure.paired_qubits import captured_qubits

from .._calibrated_form import (
    CalibratedPairForm,
    PairCalibrations,
    ResolvedRow,
    calibrated_readout,
    coupler_source_row,
)
from .core import HeraldedSpectroscopyFluxDepCfg


class HeraldedSpectroscopyFluxDepInput(ConfigBase):
    """What the operator chooses for heralded conditional spectroscopy versus bias.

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
    dc_device: Annotated[
        DeviceName,
        FieldMeta(
            label="Coupler DC source",
            description="Select the connected source that biases the coupler.",
        ),
    ]
    dc_unit: Annotated[
        Literal["A", "V", "native"],
        FieldMeta(
            label="DC source unit",
            description="Select the source's unit: A for current, V for voltage, or native for an unscaled value.",
        ),
    ]
    dc: Annotated[
        SweepCfg,
        FieldMeta(
            label="Coupler bias",
            unit="DC source unit",
            description="Enter the bias sweep in the DC source unit; it runs from Start to Stop and does not return.",
        ),
    ]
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
            description="Enter shots per frequency and X mask in one round at each bias.",
        ),
    ] = Field(gt=0)
    rounds: Annotated[
        int,
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Enter how many times to repeat the RF scan at each bias.",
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
    cfg: HeraldedSpectroscopyFluxDepCfg | None = None


def make_form(ctx: FormContext) -> "HeraldedSpectroscopyFluxDepForm":
    """Build the short Form from $qubit1, $qubit2, $mux and $coupler of this capture.

    Gate references $coupler.module.cz. Without that slot it starts as an inline
    cosine template on both qubits' wiring. Missing or inconsistent bindings
    raise ValueError. Missing calibrations leave the Form open, name the slot
    and block Run. A coupler without a DC source or flux calibration leaves the
    matching bias fields blank.
    """
    return HeraldedSpectroscopyFluxDepForm(ctx)


def _seed_coupler_bias(
    env: FormEnv, defaults: dict[str, JsonValue]
) -> dict[str, JsonValue]:
    """Start at the coupler's DC source, from integer to half flux with 10% margins."""
    seed = qubit_flux_initial_values(env, {}, component="$coupler")
    return defaults | {
        "dc_device": seed["flux_dev"],
        "dc_unit": seed["flux_unit"],
        "dc": seed["flux"],
    }


class HeraldedSpectroscopyFluxDepForm(
    CalibratedPairForm[HeraldedSpectroscopyFluxDepInput]
):
    """Fill HeraldedSpectroscopyFluxDepCfg from the operator's choices and the calibrations."""

    def __init__(self, ctx: FormContext) -> None:
        """Resolve both Xπ pulses and the readout once from this capture."""
        if ctx.parameters is None:
            raise ValueError(
                "Open an entry that binds $qubit1, $qubit2, $mux and $coupler"
            )
        self._qubits = captured_qubits(ctx, require_coupler=True)
        self._calibrations = PairCalibrations(
            ctx.parameters,
            self._qubits,
            ("x180_qubit1", "x180_qubit2"),
            calibrated_readout(ctx.parameters, self._qubits),
        )
        super().__init__(
            HeraldedSpectroscopyFluxDepInput,
            {
                "cfg": Hidden(),
                "gate": captured_cz_gate(
                    ctx, self._qubits, cosine_fallback=True, hide_swept_frequency=True
                ),
                "gain_scale": cz_probe_gain_scale(ctx),
                "dc": Range(None, None, expts=101),
                "frequency": Range(None, None, expts=1001),
                "reps": 100,
                "rounds": 10,
                "relax_delay": 1.0,
            },
            parameters=ctx.parameters,
            rows=self._calibrations.rows()
            | {
                "coupler": ResolvedRow("Coupler", f"{self._qubits.coupler}"),
                "dc_value": coupler_source_row(ctx),
            },
            initial_values=_seed_coupler_bias,
        )

    def to_cfg(
        self, value: FormModel, env: FormEnv
    ) -> HeraldedSpectroscopyFluxDepInput | FormErrors:
        """Validate the input and add the complete HeraldedSpectroscopyFluxDepCfg to it.

        A missing calibration is reported at its Resolved configuration row.
        """
        inp = super().to_cfg(value, env)
        if isinstance(inp, FormErrors):
            return inp
        errors = self._calibrations.missing(("x180_qubit1", "x180_qubit2"))
        if errors:
            return FormErrors(errors)
        try:
            cfg = HeraldedSpectroscopyFluxDepCfg.model_validate(
                {
                    "reset": inp.reset,
                    "x180_qubit1": self._calibrations.pulses["x180_qubit1"].cfg,
                    "x180_qubit2": self._calibrations.pulses["x180_qubit2"].cfg,
                    "gate": scale_cz_gains(inp.gate, inp.gain_scale),
                    "readout": self._calibrations.readout.cfg,
                    "qubit1_tone": self._qubits.qubit1_tone,
                    "qubit2_tone": self._qubits.qubit2_tone,
                    "dc_device": inp.dc_device,
                    "dc_unit": inp.dc_unit,
                    "dc": inp.dc,
                    "frequency": inp.frequency,
                    "reps": inp.reps,
                    "rounds": inp.rounds,
                    "relax_delay": inp.relax_delay,
                }
            )
        except ValidationError as exc:
            return FormErrors({tuple(e["loc"]): e["msg"] for e in exc.errors()})
        return inp.model_copy(update={"cfg": cfg})
