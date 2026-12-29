"""Short heralded two-qubit RB Form that uses the calibrated pulses and mux readout as saved."""

from pydantic import ValidationError
from zcu_tools.cfg_model import Hidden
from zcu_tools.gui.form import FormEnv, FormErrors, FormModel
from zcu_tools.gui.form_adapter import FormContext
from zcu_tools.program.v2 import Reset

from zcu_lab.v2.support.measure.cz_gate import captured_cz_gate
from zcu_lab.v2.support.measure.paired_qubits import captured_qubits
from zcu_lab.v2.support.paired_rb_inputs import RBScan

from .._calibrated_form import (
    CalibratedPairForm,
    PairCalibrations,
    classified_pair_readout,
)
from .core import RBHeraldedCfg, RepsPerMask


class RBHeraldedInput(RBScan[Reset.Cfg]):
    """What the operator chooses for heralded two-qubit RB.

    cfg is not an input: the Form adds the complete experiment settings there
    for Run.
    """

    reps: RepsPerMask
    cfg: RBHeraldedCfg | None = None


def make_form(ctx: FormContext) -> "RBHeraldedForm":
    """Build the short Form from $qubit1, $qubit2, $mux and $coupler of this capture.

    Gate references $coupler.module.cz and stays blank without that slot. Missing or
    inconsistent bindings raise ValueError. Missing calibrations or local Z corrections
    leave the Form open, name what is missing and block Run.
    """
    return RBHeraldedForm(ctx)


class RBHeraldedForm(CalibratedPairForm[RBHeraldedInput]):
    """Fill RBHeraldedCfg from the operator's choices and the calibrations."""

    def __init__(self, ctx: FormContext) -> None:
        """Resolve the played pulses and the readout once from this capture."""
        if ctx.parameters is None:
            raise ValueError("Open an entry that binds $qubit1, $qubit2 and $mux")
        self._qubits = captured_qubits(ctx, require_coupler=True)
        self._calibrations = PairCalibrations(
            ctx.parameters,
            self._qubits,
            (
                "x90_qubit1",
                "x180_qubit1",
                "x90_qubit2",
                "x180_qubit2",
            ),
            classified_pair_readout(ctx.parameters, self._qubits),
        )
        super().__init__(
            RBHeraldedInput,
            {
                "cfg": Hidden(),
                "gate": captured_cz_gate(ctx, self._qubits),
                "reps": 1000,
                "rounds": 10,
                "relax_delay": 1.0,
            },
            parameters=ctx.parameters,
            rows=self._calibrations.rows(show_readout_classes=True),
        )

    def to_cfg(self, value: FormModel, env: FormEnv) -> RBHeraldedInput | FormErrors:
        """Validate the input and add the complete RBHeraldedCfg to it.

        Every calibrated pulse shown is required. A missing calibration is reported
        at its Resolved configuration row.
        """
        inp = super().to_cfg(value, env)
        if isinstance(inp, FormErrors):
            return inp
        pulses = self._calibrations.pulses
        errors = self._calibrations.missing(pulses)
        if errors:
            return FormErrors(errors)
        try:
            cfg = RBHeraldedCfg.model_validate(
                {
                    **{name: pulse.cfg for name, pulse in pulses.items()},
                    "reset": inp.reset,
                    "gate": inp.gate,
                    "readout": self._calibrations.readout.cfg,
                    "qubit1_tone": self._qubits.qubit1_tone,
                    "qubit2_tone": self._qubits.qubit2_tone,
                    "depth": inp.depth,
                    "seed": inp.seed,
                    "reps": inp.reps,
                    "rounds": inp.rounds,
                    "relax_delay": inp.relax_delay,
                }
            )
        except ValidationError as exc:
            return FormErrors({tuple(e["loc"]): e["msg"] for e in exc.errors()})
        return inp.model_copy(update={"cfg": cfg})
