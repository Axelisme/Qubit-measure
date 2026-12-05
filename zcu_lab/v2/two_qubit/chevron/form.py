"""Fixed-capture duration scan with explicit two-line drive and GE calibration inputs."""

from zcu_tools.cfg_model import Hidden, Range, Slot
from zcu_tools.gui.form_adapter import Form, FormContext

from zcu_lab.v2.support.measure.cz_gate import captured_cz_gate
from zcu_lab.v2.support.measure.mux_forms import (
    mux_readout_initial,
)
from zcu_lab.v2.support.measure.paired_qubits import TwoQubitForm, captured_qubits

from .core import ChevronCfg


def make_form(ctx: FormContext) -> Form[ChevronCfg]:
    """Seed the chevron from the fixed qubit, mux and coupler bindings.

    Reference the captured CZ gate or start with inline cosine envelopes on
    the captured qubit wiring. Missing or inconsistent required bindings
    raise ValueError. Tone indices stay hidden. Fill scan endpoints and
    missing calibration before Run.
    """
    qubits = captured_qubits(ctx, require_coupler=True)
    readout = mux_readout_initial(ctx)
    return TwoQubitForm(
        ChevronCfg,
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
            "frequency": Range(None, None, expts=31),
            "duration": Range(None, None, expts=101),
        },
    )
