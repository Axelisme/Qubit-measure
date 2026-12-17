"""Seed the readout module and wait sweep from the current point."""

from zcu_tools.cfg_model import Range, Template
from zcu_tools.gui.form_adapter import Form, FormContext

from zcu_lab.v2.support.measure.ctx_helpers import source, t1_initial_time
from zcu_lab.v2.support.measure.seed_metadata import pulse_readout_seed_metadata

from .core import ReadoutChainT1Cfg


def make_form(ctx: FormContext) -> Form[ReadoutChainT1Cfg]:
    """Use the captured resonator readout slot, or its readout template.

    Seed the stop at the ordinary 5 × T1 relax delay, with the
    shared 30 µs T1 fallback for absent T1. Never request a qubit frequency
    or drive pulse. Capture errors follow the shared form source policies.
    """
    stop = t1_initial_time(ctx.parameters, multiplier=5.0)
    return Form(
        ReadoutChainT1Cfg,
        tree={
            "readout": source(
                ctx,
                "$resonator.module.readout",
                Template(
                    "readout",
                    bindings={"resonator": "$resonator"},
                    seed_metadata=pulse_readout_seed_metadata(gain=0.1),
                ),
            ),
            "delay": Range(0.0, stop, expts=101),
            "sampling": "linear",
        },
    )
