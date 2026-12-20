"""Fixed-capture thermal spectroscopy Form with explicit two-line probe inputs."""

from zcu_tools.cfg_model import Hidden, Range, Slot
from zcu_tools.gui.form_adapter import Form, FormContext

from zcu_lab.v2.support.measure.cz_gate import captured_cz_gate
from zcu_lab.v2.support.measure.mux_forms import (
    mux_readout_initial,
)
from zcu_lab.v2.support.measure.paired_qubits import TwoQubitForm, captured_qubits

from .core import HeraldedSpectroscopyCfg


def make_form(ctx: FormContext) -> Form[HeraldedSpectroscopyCfg]:
    """Seed the common-frequency probe from the fixed qubit and mux bindings.

    Reference the captured CZ gate when available. Convert it to inline
    before lowering gains for a weak probe. Without a gate slot or coupler
    binding, start with cosine envelopes on the captured qubit wiring.
    Missing or inconsistent qubit/mux bindings raise ValueError.
    Tone indices stay hidden. Fill the scan and missing pulse settings
    before Run. Optional DC starts disabled.
    """
    qubits = captured_qubits(ctx)
    readout = mux_readout_initial(ctx)
    return TwoQubitForm(
        HeraldedSpectroscopyCfg,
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
            "gate": captured_cz_gate(
                ctx, qubits, cosine_fallback=True, hide_swept_frequency=True
            ),
            "frequency": Range(None, None, expts=101),
            "dc_device": None,
            "dc": Range(0, 0, expts=1),
        },
    )
