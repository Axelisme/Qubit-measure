"""GE Lookback starting values from the selected qubit and resonator."""

from zcu_tools.cfg_model import FieldMeta, Slot, Template
from zcu_tools.gui.form_adapter import Form, FormContext

from zcu_lab.v2.support.measure.ctx_helpers import source, t1_initial_time
from zcu_lab.v2.twotone.ro_optimize.weights.core import GELookbackCfg


def make_form(ctx: FormContext) -> Form[GELookbackCfg]:
    """Use captured reset, Xπ and pulse readout slots, with templates for missing pulses."""
    delay = t1_initial_time(ctx.parameters, multiplier=5)
    form = Form(
        GELookbackCfg,
        tree={
            "reset": Slot("$qubit.module.reset"),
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
            "rounds": 1000,
            "relax_delay": delay,
        },
    )
    if not isinstance(delay, float):
        return form
    return form.with_seed_metadata(
        {
            ("relax_delay",): FieldMeta(
                description=(
                    "Verify this uncalibrated starting value before running. "
                    "Source: fixed constant (150 µs) because $qubit.t1 is unavailable."
                ),
                calibration="uncalibrated",
            )
        }
    )
