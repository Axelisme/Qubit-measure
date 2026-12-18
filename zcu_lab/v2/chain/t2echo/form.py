"""Seed readout-chain echo with the ordinary echo sources and sweep defaults."""

from typing import Annotated

from pydantic import Field
from zcu_tools.cfg_model import ConfigBase, FieldMeta, Range, Template
from zcu_tools.gui.form_adapter import Form, FormContext
from zcu_tools.program.v2 import Pulse, PulseReadout, SweepCfg

from zcu_lab.v2.support.measure.ctx_helpers import source
from zcu_lab.v2.support.measure.seed_metadata import pulse_readout_seed_metadata


class ReadoutChainT2EchoInput(ConfigBase):
    """Captured pulses and readout, delay sweep and phase advance in fringes per step."""

    pi2_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Pi/2 Pulse",
            description="Enter the Rabi-calibrated π/2 pulse for preparation and final projection.",
        ),
    ]
    pi_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Pi Pulse",
            description="Enter the Rabi-calibrated π pulse that refocuses the echo at mid-delay.",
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
            label="Total echo delay",
            unit="µs",
            description="Enter the sum of both free-evolution intervals (µs).",
        ),
    ]
    detune_ratio: Annotated[
        float,
        FieldMeta(
            label="Detune ratio (fringes/step)",
            description="Enter the fringe advance per delay step for the final π/2 pulse, or 0 to disable its phase ramp.",
            decimals=3,
        ),
    ] = 0.1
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


def make_form(ctx: FormContext) -> Form[ReadoutChainT2EchoInput]:
    """Select the captured X90, X180 and readout or their templates; sweep to 3 × T2 echo."""
    return Form(
        ReadoutChainT2EchoInput,
        tree={
            "pi_pulse": source(
                ctx,
                "$qubit.module.x180",
                Template("pi_pulse", bindings={"qubit": "$qubit"}),
            ),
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
            "delay": Range(0.0, "3 * $qubit.t2e", expts=101),
            "reps": 1000,
            "rounds": 10,
        },
    )
