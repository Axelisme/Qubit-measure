"""Form for the single-tone readout window and pulse-length sweep."""

from zcu_tools.cfg_model import Template
from zcu_tools.gui.form_adapter import Form, FormContext

from zcu_lab.v2.support.measure.ctx_helpers import source
from zcu_lab.v2.support.measure.readout_ranges import (
    length_sweep_range,
    readout_fallback_seed_metadata,
)

from .core import ReadoutTuneLengthCfg


def make_form(ctx: FormContext) -> Form[ReadoutTuneLengthCfg]:
    """Seed the sweep from the captured point and use templates for missing modules."""
    slot = "$resonator.module.readout"
    length = length_sweep_range(ctx, expts=31)
    return Form(
        ReadoutTuneLengthCfg,
        tree={
            "qub_pulse": source(
                ctx,
                "$qubit.module.x180",
                Template("pi_pulse", bindings={"qubit": "$qubit"}),
            ),
            "readout": source(
                ctx, slot, Template("readout", bindings={"resonator": "$resonator"})
            ),
            "length": length,
            "reps": 1000,
            "rounds": 30,
        },
    ).with_seed_metadata(readout_fallback_seed_metadata(length=length))
