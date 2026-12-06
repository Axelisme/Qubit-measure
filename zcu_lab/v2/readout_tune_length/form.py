"""Form for the single-tone readout window and pulse-length sweep."""

from zcu_tools.cfg_model import Expr, Range, Slot
from zcu_tools.gui.form_adapter import Form, FormContext

from .core import ReadoutTuneLengthCfg


def make_form(ctx: FormContext) -> Form[ReadoutTuneLengthCfg]:
    """Seed the log sweep from one quarter to four times the current ADC window.

    The same captured slot supplies fixed gain and frequency. Without a saved
    readout, leave the bounds and fixed gain and frequency blank.
    """
    slot = "$resonator.module.readout"
    has_readout = ctx.has(slot)
    return Form(
        ReadoutTuneLengthCfg,
        tree={
            "qub_pulse": Slot("$qubit.module.x180"),
            "readout": Slot(slot),
            "length": Range(
                Expr(f"0.25 * {slot}.ro_length") if has_readout else None,
                Expr(f"4 * {slot}.ro_length") if has_readout else None,
                expts=31,
            ),
            "readout_gain": Expr(f"{slot}.gain") if has_readout else None,
            "readout_freq": Expr(f"{slot}.freq") if has_readout else None,
            "reps": 1000,
            "rounds": 30,
        },
    )
