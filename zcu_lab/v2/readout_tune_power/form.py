"""Form for the single-tone readout gain sweep."""

from zcu_tools.cfg_model import Expr, Range, Slot
from zcu_tools.gui.form_adapter import Form, FormContext

from .core import ReadoutTunePowerCfg


def make_form(ctx: FormContext) -> Form[ReadoutTunePowerCfg]:
    """Seed a logarithmic sweep and fixed readout settings from the captured point.

    An absent readout slot leaves gain bounds, frequency and length blank.
    """
    slot = "$resonator.module.readout"
    has_readout = ctx.has(slot)
    return Form(
        ReadoutTunePowerCfg,
        tree={
            "qub_pulse": Slot("$qubit.module.x180"),
            "readout": Slot(slot),
            "gain": Range(
                Expr(f"0.5 * {slot}.gain") if has_readout else None,
                Expr(f"min(1.0, 1.41 * {slot}.gain)") if has_readout else None,
                expts=31,
            ),
            "readout_length": Expr(f"{slot}.ro_length") if has_readout else None,
            "readout_freq": Expr(f"{slot}.freq") if has_readout else None,
            "reps": 1000,
            "rounds": 30,
        },
    )
