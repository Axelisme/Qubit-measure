"""Short Form of idle ZZ versus coupler bias, seeded from the coupler's calibration."""

from typing import Annotated, Literal

from pydantic import Field, JsonValue, ValidationError
from zcu_tools.cfg_model import ConfigBase, DeviceName, FieldMeta, Hidden, Range
from zcu_tools.gui.form import FormEnv, FormErrors, FormModel
from zcu_tools.gui.form_adapter import FormContext
from zcu_tools.gui.session.parameters import DocumentSetCapture
from zcu_tools.program.v2 import SweepCfg

from zcu_lab.v2.support.measure.flux_defaults import qubit_flux_initial_values
from zcu_lab.v2.support.measure.paired_qubits import CapturedQubits, captured_qubits

from .._calibrated_form import (
    CalibratedPairForm,
    PairCalibrations,
    ResolvedRow,
    calibrated_readout,
    coupler_source_row,
    pair_relax_delay,
)
from .._readout import MuxResetCfg
from .core import IdleZZFluxDepCfg


class IdleZZFluxDepInput(ConfigBase):
    """What the operator chooses for idle ZZ versus coupler bias.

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
            description="Enter shots per delay and spectator branch in one round at each bias.",
        ),
    ] = Field(gt=0)
    rounds: Annotated[
        int,
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Enter how many times to repeat the delay scan at each bias.",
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
    cfg: IdleZZFluxDepCfg | None = None


def make_form(ctx: FormContext) -> "IdleZZFluxDepForm":
    """Build the short Form from $qubit1, $qubit2, $mux and $coupler of this capture.

    Missing or inconsistent bindings raise ValueError. Missing calibrations
    leave the Form open, name the slot and block Run. A coupler without a DC
    source or flux calibration leaves the matching bias fields blank.
    """
    if ctx.parameters is None:
        raise ValueError("Open an entry that binds $qubit1, $qubit2, $mux and $coupler")
    return IdleZZFluxDepForm(
        ctx, ctx.parameters, captured_qubits(ctx, require_coupler=True)
    )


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


class IdleZZFluxDepForm(CalibratedPairForm[IdleZZFluxDepInput]):
    """Fill IdleZZFluxDepCfg from the operator's choices and the captured calibrations."""

    def __init__(
        self, ctx: FormContext, parameters: DocumentSetCapture, qubits: CapturedQubits
    ) -> None:
        """Resolve the four pulses and the readout once from this capture."""
        self._qubits = qubits
        self._calibrations = PairCalibrations(
            parameters,
            qubits,
            ("x90_qubit1", "x180_qubit1", "x90_qubit2", "x180_qubit2"),
            calibrated_readout(parameters, qubits),
        )
        super().__init__(
            IdleZZFluxDepInput,
            {
                "cfg": Hidden(),
                "dc": Range(None, None, expts=101),
                "delay": Range(0, 10, expts=101),
                "reps": 1000,
                "rounds": 10,
                "relax_delay": pair_relax_delay(ctx, qubits),
            },
            parameters=parameters,
            rows=self._calibrations.rows()
            | {
                "coupler": ResolvedRow("Coupler", f"{qubits.coupler}"),
                "dc_value": coupler_source_row(ctx),
            },
            initial_values=_seed_coupler_bias,
        )

    def to_cfg(self, value: FormModel, env: FormEnv) -> IdleZZFluxDepInput | FormErrors:
        """Validate the input and add the complete IdleZZFluxDepCfg to it.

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
        errors = self._calibrations.missing(played)
        if inp.delay.step == 0:
            errors[("delay",)] = "Delay needs at least two different points"
        if errors:
            return FormErrors(errors)
        try:
            cfg = IdleZZFluxDepCfg.model_validate(
                {
                    **{name: self._calibrations.pulses[name].cfg for name in played},
                    "reset": inp.reset,
                    "readout": self._calibrations.readout.cfg,
                    "qubit1_tone": self._qubits.qubit1_tone,
                    "qubit2_tone": self._qubits.qubit2_tone,
                    "target": inp.target,
                    "dc_device": inp.dc_device,
                    "dc_unit": inp.dc_unit,
                    "dc": inp.dc,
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
