"""Form for the single-tone readout frequency sweep."""

from zcu_tools.cfg_model import Template
from zcu_tools.gui.form_adapter import Form, FormContext

from zcu_lab.v2.support.measure.ctx_helpers import source
from zcu_lab.v2.support.measure.readout_ranges import (
    fixed_readout_gain,
    fixed_readout_window,
    freq_sweep_range,
    readout_fallback_seed_metadata,
)

from .core import ReadoutTuneFreqCfg


def make_form(ctx: FormContext) -> Form[ReadoutTuneFreqCfg]:
    """Seed the sweep from the captured point and use templates for missing modules."""
    slot = "$resonator.module.readout"
    readout_gain = fixed_readout_gain(ctx)
    readout_length = fixed_readout_window(ctx)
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
            "readout_gain": readout_gain,
            "readout_length": readout_length,
            "reps": 1000,
            "rounds": 30,
        },
    ).with_seed_metadata(
        readout_fallback_seed_metadata(
            readout_gain=readout_gain, readout_length=readout_length
        )
    )
