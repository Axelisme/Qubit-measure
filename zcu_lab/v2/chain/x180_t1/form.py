"""Seed the calibrated X180, single-tone readout and T1 delay sweep."""

from zcu_tools.cfg_model import Range, Template
from zcu_tools.gui.form_adapter import Form, FormContext

from zcu_lab.v2.support.measure.ctx_helpers import source, t1_initial_time
from zcu_lab.v2.support.measure.seed_metadata import pulse_readout_seed_metadata

from .core import ReadoutChainX180T1Cfg


def make_form(ctx: FormContext) -> Form[ReadoutChainX180T1Cfg]:
    """Use the ordinary T1 pulse and delay seeds, with single-tone readout only."""
    return Form(
        ReadoutChainX180T1Cfg,
        tree={
            "pi_pulse": source(
                ctx,
                "$qubit.module.x180",
                Template("pi_pulse", bindings={"qubit": "$qubit"}),
            ),
            "readout": source(
                ctx,
                "$resonator.module.readout",
                Template(
                    "readout",
                    bindings={"resonator": "$resonator"},
                    seed_metadata=pulse_readout_seed_metadata(gain=0.1),
                ),
            ),
            "delay": Range(
                0.0, t1_initial_time(ctx.parameters, multiplier=5.0), expts=101
            ),
            "sampling": "linear",
            "reps": 1000,
            "rounds": 10,
        },
    )
