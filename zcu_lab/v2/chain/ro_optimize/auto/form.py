"""Open the chain search with ranges centered on the captured readout."""

from zcu_tools.cfg_model import Expr, Template
from zcu_tools.gui.form_adapter import Form, FormContext

from zcu_lab.v2.support.measure.ctx_helpers import source
from zcu_lab.v2.support.measure.readout_ranges import (
    auto_freq_range,
    auto_gain_range,
    auto_initial_values,
    auto_length_range,
    readout_fallback_seed_metadata,
)

from .core import ReadoutTuneAutoCfg

_REPS = 2000


def make_form(ctx: FormContext) -> Form[ReadoutTuneAutoCfg]:
    """Seed modules and search bounds from the captured point without editing it."""
    gain = auto_gain_range(ctx)
    length = auto_length_range(ctx)
    return Form(
        ReadoutTuneAutoCfg,
        tree={
            "qub_pulse": source(
                ctx,
                "$qubit.module.x180",
                Template("pi_pulse", bindings={"qubit": "$qubit"}),
            ),
            "readout": source(
                ctx,
                "$resonator.module.readout",
                Template("readout", bindings={"resonator": "$resonator"}),
            ),
            **auto_initial_values(ctx),
            "freq": auto_freq_range(ctx),
            "gain": gain,
            "length": length,
            "kappa": Expr("$resonator.kappa"),
            "reps": _REPS,
            "max_iterations": 8,
            "confirm_reps": 9 * _REPS,
        },
    ).with_seed_metadata(readout_fallback_seed_metadata(gain=gain, length=length))
