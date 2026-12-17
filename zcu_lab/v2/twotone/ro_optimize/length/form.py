"""Core-derived starting values for ro_optimize/length."""

from dataclasses import replace

from zcu_tools.cfg_model import Hidden, Slot, Template
from zcu_tools.gui.form_adapter import Form, FormContext

from zcu_lab.v2.support.measure.ctx_helpers import source, t1_initial_time
from zcu_lab.v2.support.measure.readout_ranges import (
    length_sweep_range,
    readout_fallback_seed_metadata,
)
from zcu_lab.v2.twotone.ro_optimize.length.core import LengthCfg


def make_form(ctx: FormContext) -> Form[LengthCfg]:
    """Build starting values and shape from the captured source availability."""
    readout = source(
        ctx,
        "$resonator.module.readout",
        Template(
            "readout",
            bindings={"resonator": "$resonator"},
        ),
    )
    readout = replace(readout, set={**readout.set, "ro_length": Hidden(0.0)})
    length = length_sweep_range(ctx, expts=51)
    return Form(
        LengthCfg,
        tree={
            "reset": Slot("$qubit.module.reset"),
            "qub_pulse": source(
                ctx,
                "$qubit.module.x180",
                Template("pi_pulse", bindings={"qubit": "$qubit"}),
            ),
            "readout": readout,
            "length": length,
            "relax_delay": t1_initial_time(ctx.parameters, multiplier=5),
            "reps": 1000,
            "rounds": 10,
        },
    ).with_seed_metadata(readout_fallback_seed_metadata(length=length))
