"""Core-derived starting values for ro_optimize/auto."""

from dataclasses import replace

from zcu_tools.cfg_model import Expr, Hidden, Slot, Template
from zcu_tools.gui.form_adapter import Form, FormContext

from zcu_lab.v2.support.measure.ctx_helpers import source, t1_initial_time
from zcu_lab.v2.support.measure.readout_ranges import (
    auto_freq_range,
    auto_gain_range,
    auto_initial_values,
    auto_length_range,
    readout_fallback_seed_metadata,
)

from .data import AutoOptCfg

_REPS = 500


def make_form(ctx: FormContext) -> Form[AutoOptCfg]:
    """Build a bounded search form from the point captured on Open or Reset."""
    readout = source(
        ctx,
        "$resonator.module.readout",
        Template("readout", bindings={"resonator": "$resonator"}),
    )
    readout = replace(
        readout, set={**readout.set, "freq": Hidden(0.0), "gain": Hidden(0.0)}
    )
    gain = auto_gain_range(ctx)
    length = auto_length_range(ctx)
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
            "freq": auto_freq_range(ctx),
            "gain": gain,
            "length": length,
            **auto_initial_values(ctx),
            "kappa": Expr("$resonator.kappa"),
            "relax_delay": t1_initial_time(ctx.parameters, multiplier=5),
            "reps": _REPS,
            "confirm_reps": 9 * _REPS,
        },
    ).with_seed_metadata(readout_fallback_seed_metadata(gain=gain, length=length))
