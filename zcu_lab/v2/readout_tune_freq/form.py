"""Form for the single-tone readout frequency sweep."""

from zcu_tools.cfg_model import Expr, Template
from zcu_tools.gui.form_adapter import Form, FormContext

from zcu_lab.templates import READOUT_ADC_WINDOW_US
from zcu_lab.v2.support.measure.ctx_helpers import source
from zcu_lab.v2.support.measure.readout_ranges import (
    fixed_readout_gain,
    freq_sweep_range,
)

from .core import ReadoutTuneFreqCfg


def make_form(ctx: FormContext) -> Form[ReadoutTuneFreqCfg]:
    """Seed the sweep from the captured point and use templates for missing modules."""
    slot = "$resonator.module.readout"
    return Form(
        ReadoutTuneFreqCfg,
        tree={
            "qub_pulse": source(
                ctx,
                "$qubit.module.x180",
                Template("pi_pulse", bindings={"qubit": "$qubit"}),
            ),
            "readout": source(
                ctx, slot, Template("readout", bindings={"resonator": "$resonator"})
            ),
            "freq": freq_sweep_range(ctx, kappa_halfwidth=1.0, expts=31),
            "readout_gain": fixed_readout_gain(ctx),
            "readout_length": Expr(f"{slot}.ro_length")
            if ctx.has(slot)
            else READOUT_ADC_WINDOW_US,
            "reps": 1000,
            "rounds": 30,
        },
    )
