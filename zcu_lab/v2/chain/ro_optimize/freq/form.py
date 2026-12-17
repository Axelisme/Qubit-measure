"""Form for the single-tone readout frequency sweep."""

from dataclasses import replace

from zcu_tools.cfg_model import Hidden, Template
from zcu_tools.gui.form_adapter import Form, FormContext

from zcu_lab.v2.support.measure.ctx_helpers import source
from zcu_lab.v2.support.measure.readout_ranges import (
    freq_sweep_range,
)

from .core import ReadoutTuneFreqCfg


def make_form(ctx: FormContext) -> Form[ReadoutTuneFreqCfg]:
    """Seed the sweep from the captured point and use templates for missing modules."""
    slot = "$resonator.module.readout"
    readout = source(
        ctx, slot, Template("readout", bindings={"resonator": "$resonator"})
    )
    readout = replace(readout, set={**readout.set, "freq": Hidden(0.0)})
    return Form(
        ReadoutTuneFreqCfg,
        tree={
            "qub_pulse": source(
                ctx,
                "$qubit.module.x180",
                Template("pi_pulse", bindings={"qubit": "$qubit"}),
            ),
            "readout": readout,
            "freq": freq_sweep_range(ctx, kappa_halfwidth=1.0, expts=31),
            "reps": 1000,
            "rounds": 30,
        },
    )
