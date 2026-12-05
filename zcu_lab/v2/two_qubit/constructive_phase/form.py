"""Fixed-capture duration scan with a CZ gate and GE calibration inputs."""

from zcu_tools.cfg_model import Hidden, Range, Slot, Template
from zcu_tools.gui.form_adapter import Form, FormContext

from zcu_lab.v2.support.measure.ctx_helpers import source
from zcu_lab.v2.support.measure.cz_gate import captured_cz_gate
from zcu_lab.v2.support.measure.mux_forms import mux_readout_seed_metadata
from zcu_lab.v2.support.measure.paired_qubits import TwoQubitForm, captured_qubits

from .core import ConstructivePhaseCfg


def make_form(ctx: FormContext) -> Form[ConstructivePhaseCfg]:
    """Seed pulses, hidden tone positions and a full turn of relative phase.

    Relative phase stays editable. The operator supplies both duration endpoints.

    Use the captured CZ gate or start with cosine pulses on the captured qubit
    wiring. The template leaves carrier, gain, duration and Nyquist zone unset.
    Missing or linear qubit tone classifiers, or missing radii, stay Invalid.
    Run GE Post first; Open/Defaults never performs acquisition.
    """
    qubits = captured_qubits(ctx, require_coupler=True)
    gate = captured_cz_gate(ctx, qubits)
    gate_seed = (
        gate
        if ctx.has(gate.path)
        else Template(
            "cz_gate", bindings={"qubit1": qubits.qubit1, "qubit2": qubits.qubit2}
        )
    )
    readout = source(
        ctx,
        "$mux.module.readout",
        Template("readout/mux:blank"),
    )
    return TwoQubitForm(
        ConstructivePhaseCfg,
        readout_of=lambda cfg: cfg.readout,
        tree={
            "reps": 1000,
            "rounds": 10,
            "relax_delay": 1.0,
            "qubit1_tone": Hidden(qubits.qubit1_tone),
            "qubit2_tone": Hidden(qubits.qubit2_tone),
            "reset": None,
            "x180_qubit1": Slot("$qubit1.module.x180"),
            "x180_qubit2": Slot("$qubit2.module.x180"),
            "readout": readout,
            "gate": gate_seed,
            "relative_phase": Range(-180.0, 180.0, expts=51),
            "duration": Range(None, None, expts=101),
        },
    ).with_seed_metadata(mux_readout_seed_metadata(readout))
