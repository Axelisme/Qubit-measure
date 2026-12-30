"""Seed amplitude Rabi drive, readout and gain sweep from the current point."""

from dataclasses import replace

from zcu_tools.cfg_model import Hidden, Range, Template
from zcu_tools.gui.form_adapter import Form, FormContext

from zcu_lab.v2.support.measure.ctx_helpers import source
from zcu_lab.v2.support.measure.rabi_initial_values import amp_rabi_initial_pulse

from .core import ReadoutChainAmpRabiCfg


def make_form(ctx: FormContext) -> Form[ReadoutChainAmpRabiCfg]:
    """Seed the ordinary Rabi drive and gain sweep with single-tone readout only."""
    pulse = amp_rabi_initial_pulse(ctx.parameters)
    pulse = replace(pulse, set={**pulse.set, "gain": Hidden(0.0)})
    return Form(
        ReadoutChainAmpRabiCfg,
        tree={
            "qub_pulse": pulse,
            "readout": source(
                ctx,
                "$resonator.module.readout",
                Template("readout", bindings={"resonator": "$resonator"}),
            ),
            "gain": Range(-0.3, 1.0, expts=51),
            "reps": 1000,
            "rounds": 10,
        },
    )
