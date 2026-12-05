"""Fixed-capture inputs for paired two-qubit RB."""

from zcu_tools.cfg_model import Hidden, Slot
from zcu_tools.gui.form_adapter import Form, FormContext

from zcu_lab.v2.support.measure.cz_gate import captured_cz_gate
from zcu_lab.v2.support.measure.mux_forms import mux_readout_seed_metadata
from zcu_lab.v2.support.measure.paired_qubits import TwoQubitForm, captured_qubits

from .core import RBHeraldedCfg


def make_form(ctx: FormContext) -> Form[RBHeraldedCfg]:
    """Capture role identities, X90/X180/readout slots and the ordered CZ gate.

    Missing pulse/readout slots or correction fields stay Invalid, never zero
    or simulator defaults. Circle centers and radii come from the saved role-tone
    readout classifiers. Reset choices follow this experiment's accepted module types.
    All pulse and correction initial values remain operator-overridable; Run
    uses the accepted fixed capture, not current aliases or library.
    """
    qubits = captured_qubits(ctx, require_coupler=True)
    readout = Slot("$mux.module.readout")
    return TwoQubitForm(
        RBHeraldedCfg,
        readout_of=lambda cfg: cfg.readout,
        tree={
            "reps": 1000,
            "rounds": 10,
            "relax_delay": 1.0,
            "qubit1_tone": Hidden(qubits.qubit1_tone),
            "qubit2_tone": Hidden(qubits.qubit2_tone),
            "reset": None,
            "x90_qubit1": Slot("$qubit1.module.x90"),
            "x90_qubit2": Slot("$qubit2.module.x90"),
            "x180_qubit1": Slot("$qubit1.module.x180"),
            "x180_qubit2": Slot("$qubit2.module.x180"),
            "readout": readout,
            "gate": captured_cz_gate(ctx, qubits),
        },
    ).with_seed_metadata(mux_readout_seed_metadata(readout))
