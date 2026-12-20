"""Short single-shot GE Form that uses the calibrated pulses and mux readout as they are."""

from typing import Annotated

from pydantic import Field, ValidationError
from zcu_tools.cfg_model import ConfigBase, FieldMeta, Hidden
from zcu_tools.gui.form import FormEnv, FormErrors, FormModel, FormPath
from zcu_tools.gui.form_adapter import FormContext
from zcu_tools.gui.session.parameters import DocumentSetCapture

from zcu_lab.v2.support.measure.mux_forms import mux_relax_delay
from zcu_lab.v2.support.measure.paired_qubits import CapturedQubits, captured_qubits

from .._calibrated_form import (
    CalibratedPairForm,
    ResolvedRow,
    calibrated_pulse,
    mux_readout,
    tone_text,
)
from .._readout import MuxResetCfg
from .core import SingleshotGECfg


class SingleshotGEInput(ConfigBase):
    """What the operator chooses for two-qubit single-shot GE.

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
    shots: Annotated[
        int,
        FieldMeta(
            label="Shots",
            unit="count",
            description="Enter the shots to attempt after each of the four preparations.",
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
    cfg: SingleshotGECfg | None = None


def make_form(ctx: FormContext) -> "SingleshotGEForm":
    """Build the short Form from $qubit1, $qubit2 and $mux of this capture.

    Missing or inconsistent bindings raise ValueError. Missing calibrations
    leave the Form open, name the slot and block Run. The readout may lack
    classifiers, because this experiment measures them.
    """
    if ctx.parameters is None:
        raise ValueError("Open an entry that binds $qubit1, $qubit2 and $mux")
    return SingleshotGEForm(ctx, ctx.parameters, captured_qubits(ctx))


class SingleshotGEForm(CalibratedPairForm[SingleshotGEInput]):
    """Fill SingleshotGECfg from the operator's choices and the captured calibrations."""

    def __init__(
        self, ctx: FormContext, parameters: DocumentSetCapture, qubits: CapturedQubits
    ) -> None:
        """Resolve both Xπ pulses and the readout once from this capture."""
        self._qubits = qubits
        self._readout = mux_readout(parameters)
        self._x180_qubit1 = calibrated_pulse(parameters, "$qubit1.module.x180")
        self._x180_qubit2 = calibrated_pulse(parameters, "$qubit2.module.x180")
        readout = self._readout.cfg
        super().__init__(
            SingleshotGEInput,
            {
                "cfg": Hidden(),
                # Each qubit's g or e cloud merges two preparations: 100000 shots.
                "shots": 50000,
                "relax_delay": mux_relax_delay(ctx, (qubits.qubit1, qubits.qubit2)),
            },
            parameters=parameters,
            rows={
                "qubit1": ResolvedRow(
                    "Qubit1", tone_text(qubits.qubit1, readout, qubits.qubit1_tone)
                ),
                "qubit2": ResolvedRow(
                    "Qubit2", tone_text(qubits.qubit2, readout, qubits.qubit2_tone)
                ),
                "x180_qubit1": ResolvedRow("Qubit1 Xπ", self._x180_qubit1.text),
                "x180_qubit2": ResolvedRow("Qubit2 Xπ", self._x180_qubit2.text),
                "readout": ResolvedRow("Mux readout", self._readout.text),
            },
        )

    def to_cfg(self, value: FormModel, env: FormEnv) -> SingleshotGEInput | FormErrors:
        """Validate the input and add the complete SingleshotGECfg to it.

        A missing calibration is reported at its Resolved configuration row.
        """
        inp = super().to_cfg(value, env)
        if isinstance(inp, FormErrors):
            return inp
        errors: dict[FormPath, str] = {
            (name,): f"{label}: {module.text}"
            for name, label, module in (
                ("x180_qubit1", "Qubit1 Xπ", self._x180_qubit1),
                ("x180_qubit2", "Qubit2 Xπ", self._x180_qubit2),
                ("readout", "Mux readout", self._readout),
            )
            if module.cfg is None
        }
        if errors:
            return FormErrors(errors)
        try:
            cfg = SingleshotGECfg.model_validate(
                {
                    "reset": inp.reset,
                    "x180_qubit1": self._x180_qubit1.cfg,
                    "x180_qubit2": self._x180_qubit2.cfg,
                    "readout": self._readout.cfg,
                    "qubit1_tone": self._qubits.qubit1_tone,
                    "qubit2_tone": self._qubits.qubit2_tone,
                    "shots": inp.shots,
                    "relax_delay": inp.relax_delay,
                }
            )
        except ValidationError as exc:
            return FormErrors({tuple(e["loc"]): e["msg"] for e in exc.errors()})
        return inp.model_copy(update={"cfg": cfg})
