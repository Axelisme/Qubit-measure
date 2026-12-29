"""Starting values and form deviations for twotone/freq; Qt-free data only."""

from zcu_tools.cfg_model import Hidden, Range, Slot, Template
from zcu_tools.gui.form_adapter import Form, FormContext

from zcu_lab.v2.support.measure.ctx_helpers import source
from zcu_lab.v2.twotone.freq.core import FreqCfg


def make_form(_ctx: FormContext) -> Form[FreqCfg]:
    """Build starting values and shape from the captured source availability."""
    return Form(
        FreqCfg,
        tree={
            "reset": Slot("$qubit.module.reset"),
            "init_pulse": None,
            "qub_pulse": Template(
                "qub_probe",
                bindings={"qubit": "$qubit"},
                # Run replaces probe frequency with the scan.
                set={"freq": Hidden(0.0), "gain": 0.1, "waveform.length": 1.0},
            ),
            "readout": source(
                _ctx,
                "$resonator.module.readout",
                Template("readout", bindings={"resonator": "$resonator"}),
            ),
            "freq": Range.around("$qubit.freq", "20 * $qubit.kappa", expts=301),
            "relax_delay": 1.0,
            "reps": 1000,
            "rounds": 10,
        },
    )
