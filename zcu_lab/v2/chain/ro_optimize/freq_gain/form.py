"""Seed the frequency and gain map from the point captured at Open or Reset."""

from dataclasses import replace

from zcu_tools.cfg_model import Hidden, Template
from zcu_tools.gui.form_adapter import Form, FormContext

from zcu_lab.v2.support.measure.ctx_helpers import source
from zcu_lab.v2.support.measure.readout_ranges import (
    freq_sweep_range,
    gain_sweep_range,
    readout_fallback_seed_metadata,
)

from .core import ReadoutTuneFreqGainCfg


def make_form(ctx: FormContext) -> Form[ReadoutTuneFreqGainCfg]:
    """Use captured readout defaults and templates where modules are missing."""
    gain = gain_sweep_range(ctx, fallback=(0.01, 1.0))
    readout = source(
        ctx,
        "$resonator.module.readout",
        Template("readout", bindings={"resonator": "$resonator"}),
    )
    readout = replace(
        readout, set={**readout.set, "freq": Hidden(0.0), "gain": Hidden(0.0)}
    )
    return Form(
        ReadoutTuneFreqGainCfg,
        tree={
            "qub_pulse": source(
                ctx,
                "$qubit.module.x180",
                Template("pi_pulse", bindings={"qubit": "$qubit"}),
            ),
            "readout": readout,
            "freq": freq_sweep_range(ctx),
            "gain": gain,
            "reps": 1000,
            "rounds": 10,
        },
    ).with_seed_metadata(readout_fallback_seed_metadata(gain=gain))
