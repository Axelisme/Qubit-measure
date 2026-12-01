"""Each form exposes length and exactly one outer sweep; the other stays None."""

from zcu_tools.cfg_model import Hidden, Range, Slot, Template
from zcu_tools.gui.form_adapter import Form, FormContext

from zcu_lab.v2.singleshot.t1_tone_sweep.freq import T1WithToneSweepCfg as FreqCfg
from zcu_lab.v2.singleshot.t1_tone_sweep.gain import T1WithToneSweepCfg as GainCfg
from zcu_lab.v2.support.measure.ctx_helpers import source, t1_initial_time


def _length_sweep(ctx: FormContext) -> Range:
    # Zero is not a valid probe duration; the operator must choose the start.
    stop = t1_initial_time(ctx.parameters, multiplier=5.0, with_tone=True)
    return Range(None, stop, expts=51)


def make_form_gain(ctx: FormContext) -> Form[GainCfg]:
    """Build starting values and shape from the captured source availability."""
    relax_delay = t1_initial_time(ctx.parameters, multiplier=5.0)
    return Form(
        GainCfg,
        tree={
            "reset": Slot("$qubit.module.reset"),
            "pi_pulse": source(
                ctx,
                "$qubit.module.x180",
                Template("pi_pulse", bindings={"qubit": "$qubit"}),
            ),
            "probe_pulse": Template(
                "res_probe",
                bindings={"resonator": "$resonator"},
                # Run supplies the outer gain scan; keep waveform baseline.
                set={"gain": Hidden(0.0)},
            ),
            "readout": source(
                ctx,
                "$resonator.module.readout",
                Template("readout", bindings={"resonator": "$resonator"}),
            ),
            "delay": _length_sweep(ctx),
            "gain": Range(0.0, 1.0, expts=31),
            "freq": Hidden(),
            "relax_delay": relax_delay,
            "sampling": "linear",
            "reps": 1000,
            "rounds": 10,
        },
    )


def make_form_freq(ctx: FormContext) -> Form[FreqCfg]:
    """Build starting values and shape from the captured source availability."""
    relax_delay = t1_initial_time(ctx.parameters, multiplier=5.0)
    return Form(
        FreqCfg,
        tree={
            "reset": Slot("$qubit.module.reset"),
            "pi_pulse": source(
                ctx,
                "$qubit.module.x180",
                Template("pi_pulse", bindings={"qubit": "$qubit"}),
            ),
            "probe_pulse": Template(
                "res_probe",
                bindings={"resonator": "$resonator"},
                # Run supplies the outer freq scan; keep waveform baseline.
                set={"freq": Hidden(0.0)},
            ),
            "readout": source(
                ctx,
                "$resonator.module.readout",
                Template("readout", bindings={"resonator": "$resonator"}),
            ),
            "delay": _length_sweep(ctx),
            "freq": Range.around("$resonator.freq", "1.5 * $resonator.kappa", expts=31),
            "gain": Hidden(),
            "relax_delay": relax_delay,
            "sampling": "linear",
            "reps": 1000,
            "rounds": 10,
        },
    )
