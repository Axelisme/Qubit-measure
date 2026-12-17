"""Seed readout-chain Ramsey with the ordinary Ramsey sources and sweep defaults."""

from typing import Annotated

from pydantic import Field
from zcu_tools.cfg_model import ConfigBase, FieldMeta, Range, Template
from zcu_tools.gui.form_adapter import Form, FormContext
from zcu_tools.program.v2 import Pulse, PulseReadout, SweepCfg

from zcu_lab.v2.support.measure.ctx_helpers import source
from zcu_lab.v2.support.measure.seed_metadata import pulse_readout_seed_metadata


class ReadoutChainT2RamseyInput(ConfigBase):
    """Captured pulse and readout, delay sweep and phase advance in fringes per step."""

    pi2_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="π/2 pulse",
            description="Select the calibrated pulse used for both π/2 rotations; its RF carrier stays fixed.",
        ),
    ]
    readout: Annotated[
        PulseReadout.Cfg,
        FieldMeta(
            label="Readout",
            description="Select the single-tone pulse and integration window for both reads.",
        ),
    ]
    delay: Annotated[
        SweepCfg,
        FieldMeta(
            label="Free-evolution delay",
            unit="µs",
            description="Sweep the wait between the two π/2 pulses.",
        ),
    ]
    detune_ratio: Annotated[
        float,
        FieldMeta(
            label="Detune ratio (fringes/step)",
            description="Enter the number of fringes per delay step for the final-pulse phase ramp.",
            decimals=3,
        ),
    ] = 0.05
    reps: Annotated[
        int,
        Field(gt=0),
        FieldMeta(
            label="Reps",
            unit="count",
            description="Number of eight-segment cycles per point per round.",
        ),
    ] = 1
    rounds: Annotated[
        int,
        Field(gt=0),
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Number of software acquisition rounds.",
        ),
    ] = 1


def make_form(ctx: FormContext) -> Form[ReadoutChainT2RamseyInput]:
    """Select the captured X90 and readout or their templates; sweep to 3 × T2*."""
    return Form(
        ReadoutChainT2RamseyInput,
        tree={
            "pi2_pulse": source(
                ctx,
                "$qubit.module.x90",
                Template("pi2_pulse", bindings={"qubit": "$qubit"}),
            ),
            "readout": source(
                ctx,
                "$resonator.module.readout",
                Template(
                    "readout",
                    bindings={"resonator": "$resonator"},
                    seed_metadata=pulse_readout_seed_metadata(gain=0.1),
                ),
            ),
            "delay": Range(0.0, "3 * $qubit.t2r", expts=101),
            "reps": 1000,
            "rounds": 10,
        },
    )
