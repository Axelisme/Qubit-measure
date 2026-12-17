"""Core-derived starting values for ro_optimize/auto."""

from dataclasses import replace

from zcu_tools.cfg_model import Hidden, Slot, Template
from zcu_tools.gui.form_adapter import Form, FormContext

from zcu_lab.v2.support.measure.ctx_helpers import source, t1_initial_time
from zcu_lab.v2.support.measure.readout_ranges import (
    freq_sweep_range,
    gain_sweep_range,
    length_sweep_range,
    readout_fallback_seed_metadata,
)
from zcu_lab.v2.twotone.ro_optimize.auto.core import AutoOptCfg


def make_form(ctx: FormContext) -> Form[AutoOptCfg]:
    """Build starting values and shape from the captured source availability."""
    readout = source(
        ctx,
        "$resonator.module.readout",
        Template(
            "readout",
            bindings={"resonator": "$resonator"},
        ),
    )
    readout = replace(
        readout, set={**readout.set, "freq": Hidden(0.0), "gain": Hidden(0.0)}
    )
    gain = gain_sweep_range(ctx, fallback=(0.0, 1.0), expts=51)
    length = length_sweep_range(ctx, expts=51)
    return Form(
        AutoOptCfg,
        tree={
            "reset": Slot("$qubit.module.reset"),
            "qub_pulse": source(
                ctx,
                "$qubit.module.x180",
                Template("pi_pulse", bindings={"qubit": "$qubit"}),
            ),
            "readout": readout,
            "freq": freq_sweep_range(ctx, kappa_halfwidth=0.2, expts=51),
            "gain": gain,
            "length": length,
            "relax_delay": t1_initial_time(ctx.parameters, multiplier=5),
            "reps": 1000,
            "rounds": 10,
            "num_points": 1001,
        },
    ).with_seed_metadata(readout_fallback_seed_metadata(gain=gain, length=length))
