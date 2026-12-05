"""Form for the single-tone readout frequency sweep."""

from zcu_tools.cfg_model import Expr, Slot
from zcu_tools.gui.form_adapter import Form, FormContext

from .core import ReadoutTuneFreqCfg


def make_form(ctx: FormContext) -> Form[ReadoutTuneFreqCfg]:
    """Leave frequency bounds blank and seed fixed gain and window from the point.

    Without a saved readout slot, leave gain and window blank as well.
    """
    slot = "$resonator.module.readout"
    has_readout = ctx.has(slot)
    return Form(
        ReadoutTuneFreqCfg,
        tree={
            "qub_pulse": Slot("$qubit.module.x180"),
            "readout": Slot(slot),
            "freq_start": None,
            "freq_stop": None,
            "freq_expts": 31,
            "readout_gain": Expr(f"{slot}.gain") if has_readout else None,
            "readout_length": Expr(f"{slot}.ro_length") if has_readout else None,
            "reps": 1000,
            "rounds": 30,
        },
    )
