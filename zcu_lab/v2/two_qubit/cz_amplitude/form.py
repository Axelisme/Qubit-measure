"""Fixed-capture two-line CZ amplitude inputs, never borrowed from another Form."""

from zcu_tools.cfg_model import Hidden, Range, Slot, Template
from zcu_tools.gui.form_adapter import Form, FormContext

from zcu_lab.v2.support.measure.cz_gate import captured_cz_gate
from zcu_lab.v2.support.measure.mux_forms import (
    mux_readout_initial,
)
from zcu_lab.v2.support.measure.paired_qubits import TwoQubitForm, captured_qubits

from .core import CZAmplitudeCfg


def make_form(ctx: FormContext) -> Form[CZAmplitudeCfg]:
    """Seed editable pulses and readout from fixed qubit and coupler bindings.

    Qubit1/Qubit2 require circle classifiers with radius from GE Post. Reset starts None.

    Use the captured CZ gate or start with cosine pulses on the captured qubit
    wiring. The template leaves carrier, gain, duration and Nyquist zone unset.
    Enter a common scale range before running.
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
    readout = mux_readout_initial(ctx)
    return TwoQubitForm(
        CZAmplitudeCfg,
        readout_of=lambda cfg: cfg.readout,
        tree={
            "reps": 1000,
            "rounds": 10,
            "relax_delay": 1.0,
            "qubit1_tone": Hidden(qubits.qubit1_tone),
            "qubit2_tone": Hidden(qubits.qubit2_tone),
            "reset": None,
            "gate": gate_seed,
            "x180_qubit1": Slot("$qubit1.module.x180"),
            "x180_qubit2": Slot("$qubit2.module.x180"),
            "readout": readout,
            "scale": Range(None, None, expts=101),
        },
    )
