"""Flux-dependent spectroscopy starting values and named device selection."""

from zcu_tools.cfg_model import Hidden, Range, Slot, Template
from zcu_tools.gui.form_adapter import Form, FormContext

from zcu_lab.v2.support.measure.ctx_helpers import source
from zcu_lab.v2.support.measure.flux_defaults import qubit_flux_initial_values

from .core import FreqFluxCfg


def make_form(_ctx: FormContext) -> Form[FreqFluxCfg]:
    """Build starting values and shape from the captured source availability."""
    return Form(
        FreqFluxCfg,
        initial_values=qubit_flux_initial_values,
        tree={
            "reset": Slot("$qubit.module.reset"),
            "init_pulse": Hidden(),
            "qub_pulse": Template(
                "qub_probe",
                bindings={"qubit": "$qubit"},
                set={"freq": Hidden(0.0)},
            ),
            "readout": source(
                _ctx,
                "$resonator.module.readout",
                Template("readout", bindings={"resonator": "$resonator"}),
            ),
            "freq": Range(None, None, expts=1001),
            "flux": Range(None, None, expts=101),
            "relax_delay": 1.0,
            "reps": 1000,
            "rounds": 10,
        },
    )
