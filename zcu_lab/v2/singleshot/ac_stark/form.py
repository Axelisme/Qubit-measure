"""Starting values for singleshot/ac_stark; sources are captured at Open/Reset."""

from zcu_tools.cfg_model import Expr, FieldMeta, Hidden, PulseSpec, Range, Template
from zcu_tools.gui.form_adapter import Form, FormContext
from zcu_tools.resources.context.library import library_key_kind
from zcu_tools.resources.entry import RoleResolutionError

from zcu_lab.v2.singleshot.ac_stark.core import AcStarkCfg
from zcu_lab.v2.support.measure.ctx_helpers import source, t1_initial_time


def make_form(ctx: FormContext) -> Form[AcStarkCfg]:
    """Build starting values from the fixed capture; source faults propagate."""
    x180 = "$qubit.module.x180"
    mixer_source = f"{x180}.mixer_freq"
    mixer_seed: Expr | None = Expr(mixer_source)
    # Choose the seed from the fixed capture (ADR-0073) without expanding the pulse.
    parameters = ctx.parameters
    try:
        has_x180 = ctx.has(x180)
    except RoleResolutionError:
        # Keep the expression so an unresolved reference is reported on the field.
        has_x180 = False
    if parameters is not None and has_x180:
        key = parameters.library_key(x180)
        if library_key_kind(key) == "module":
            pulse = parameters.library.module_spec(key)
            # A valid pulse with no mixer needs a direct null, not a numeric expression.
            if isinstance(pulse, PulseSpec) and pulse.mixer_freq is None:
                mixer_seed = None

    form = Form(
        AcStarkCfg,
        tree={
            "reset": None,
            "init_pulse": None,
            "stark_pulse1": Template(
                "res_probe",
                bindings={"resonator": "$resonator"},
                set={
                    # Run supplies the cavity gain scan.
                    "gain": Hidden(0.0),
                    "waveform.length": Expr(
                        "$qubit.module.x180.waveform.length + 1.0 / $resonator.kappa"
                    ),
                },
            ),
            "stark_pulse2": Template(
                "pi_pulse",
                bindings={"qubit": "$qubit"},
                set={
                    # Run supplies the qubit frequency scan.
                    "freq": Hidden(0.0),
                    "waveform.length": Expr("$qubit.module.x180.waveform.length"),
                    "mixer_freq": mixer_seed,
                    "pre_delay": Expr("1.0 / $resonator.kappa"),
                    "post_delay": Expr("0.5 / $resonator.kappa"),
                },
            ),
            "readout": source(
                ctx,
                "$resonator.module.readout",
                Template("readout", bindings={"resonator": "$resonator"}),
            ),
            "gain": Range(0.0, 0.22, expts=301),
            "freq": Range("$qubit.freq - 700.0", "$qubit.freq + 100.0", expts=801),
            "relax_delay": t1_initial_time(ctx.parameters, multiplier=5),
            "reps": 1000,
            "rounds": 10,
        },
    )
    if mixer_seed is None:
        return form.with_seed_metadata(
            {
                ("stark_pulse2", "module", "mixer_freq"): FieldMeta(
                    description=mixer_source
                )
            }
        )
    return form
