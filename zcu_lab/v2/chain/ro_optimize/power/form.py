"""Form for the single-tone readout gain sweep."""

from zcu_tools.cfg_model import Expr, Template
from zcu_tools.gui.form_adapter import Form, FormContext

from zcu_lab.v2.support.measure.ctx_helpers import source
from zcu_lab.v2.support.measure.readout_ranges import (
    fixed_readout_window,
    gain_sweep_range,
    readout_fallback_seed_metadata,
)

from .core import ReadoutTunePowerCfg


def make_form(ctx: FormContext) -> Form[ReadoutTunePowerCfg]:
    """Seed the sweep from the captured point and use templates for missing modules."""
    slot = "$resonator.module.readout"
    gain = gain_sweep_range(ctx, fallback=(0.01, 1.0), expts=31)
    readout_length = fixed_readout_window(ctx)
    return Form(
        ReadoutTunePowerCfg,
        tree={
            "qub_pulse": source(
                ctx,
                "$qubit.module.x180",
                Template("pi_pulse", bindings={"qubit": "$qubit"}),
            ),
            "readout": source(
                ctx, slot, Template("readout", bindings={"resonator": "$resonator"})
            ),
            "gain": gain,
            "readout_length": readout_length,
            "readout_freq": Expr(
                f"{slot}.freq" if ctx.has(slot) else "$resonator.freq"
            ),
            "reps": 1000,
            "rounds": 30,
        },
    ).with_seed_metadata(
        readout_fallback_seed_metadata(gain=gain, readout_length=readout_length)
    )
