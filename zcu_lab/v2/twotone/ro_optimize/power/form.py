"""Core-derived starting values for ro_optimize/power."""

from dataclasses import replace

from zcu_tools.cfg_model import Hidden, Slot, Template
from zcu_tools.gui.form_adapter import Form, FormContext

from zcu_lab.v2.support.measure.ctx_helpers import source, t1_initial_time
from zcu_lab.v2.support.measure.readout_ranges import (
    gain_sweep_range,
    readout_fallback_seed_metadata,
)
from zcu_lab.v2.twotone.ro_optimize.power.core import PowerCfg


def make_form(ctx: FormContext) -> Form[PowerCfg]:
    """Build from captured sources; wait starts at 0.01*T1, relax_delay at 5*T1."""
    readout = source(
        ctx,
        "$resonator.module.readout",
        Template(
            "readout",
            bindings={"resonator": "$resonator"},
        ),
    )
    readout = replace(readout, set={**readout.set, "gain": Hidden(0.0)})
    gain = gain_sweep_range(ctx, fallback=(0.0, 1.0), expts=101)
    return Form(
        PowerCfg,
        tree={
            "reset": Slot("$qubit.module.reset"),
            "qub_pulse": source(
                ctx,
                "$qubit.module.x180",
                Template("pi_pulse", bindings={"qubit": "$qubit"}),
            ),
            "readout": readout,
            "gain": gain,
            "wait": t1_initial_time(ctx.parameters, multiplier=0.01),
            "relax_delay": t1_initial_time(ctx.parameters, multiplier=5),
            "reps": 1000,
            "rounds": 10,
        },
    ).with_seed_metadata(readout_fallback_seed_metadata(gain=gain))
