"""Fast-flux relaxation starting values from fixed Open/Reset captures."""

from zcu_tools.cfg_model import Expr, Hidden, Range, Slot, Template
from zcu_tools.gui.form_adapter import Form, FormContext

from zcu_lab.v2.support.measure.ctx_helpers import source, t1_initial_time

from .core import T1Cfg


def make_form(ctx: FormContext) -> Form[T1Cfg]:
    """Seed the duration Stop from calibrated T1; leave it blank without calibration."""
    duration_estimate = t1_initial_time(ctx.parameters, multiplier=5.0)
    # An expression cites measured T1; the literal first-shot estimate is not a scan calibration.
    duration_stop = duration_estimate if isinstance(duration_estimate, Expr) else None
    return Form(
        T1Cfg,
        tree={
            "reset": Slot("$qubit.module.reset"),
            "pi_pulse": source(
                ctx,
                "$qubit.module.x180",
                Template("pi_pulse", bindings={"qubit": "$qubit"}),
            ),
            "flux_pulse": Template(
                "flux_pulse",
                bindings={"qubit": "$qubit"},
                # Run supplies gain; length remains a waveform-shape baseline.
                set={"gain": Hidden(0.0), "waveform.length": 0.1},
            ),
            "readout": source(
                ctx,
                "$resonator.module.readout",
                Template("readout", bindings={"resonator": "$resonator"}),
            ),
            "gain": Range(0.0, 0.0, expts=1),
            "length": Range(0.1, duration_stop, expts=101),
            "relax_delay": t1_initial_time(ctx.parameters, multiplier=5.0),
            "reps": 1000,
            "rounds": 10,
        },
    )
