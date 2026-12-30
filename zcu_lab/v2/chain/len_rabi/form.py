"""Experiment starting values from fixed captures and injected templates."""

from zcu_tools.cfg_model import Range, Template
from zcu_tools.gui.form_adapter import Form, FormContext

from zcu_lab.v2.support.measure.ctx_helpers import source
from zcu_lab.v2.support.measure.rabi_initial_values import len_rabi_length_stop

from .core import ReadoutChainLenRabiCfg


def make_form(ctx: FormContext) -> Form[ReadoutChainLenRabiCfg]:
    """Build starting values and shape from the captured source availability."""
    length_stop = len_rabi_length_stop(ctx.parameters)
    qub_pulse = source(
        ctx,
        "$qubit.module.x180",
        Template("qub_probe", bindings={"qubit": "$qubit"}, set={"gain": 1.0}),
    )
    return Form(
        ReadoutChainLenRabiCfg,
        tree={
            "qub_pulse": qub_pulse,
            "readout": source(
                ctx,
                "$resonator.module.readout",
                Template("readout", bindings={"resonator": "$resonator"}),
            ),
            "length": Range(0.03, length_stop, expts=101),
            "reps": 1000,
            "rounds": 10,
        },
    )
