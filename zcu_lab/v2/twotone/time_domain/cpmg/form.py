"""Shared time-window inputs and captured pulse selections for CPMG."""

from typing import Annotated

from pydantic import Field, model_validator
from zcu_tools.cfg_model import ConfigBase, Expr, FieldMeta, LogPoints, Slot, Template
from zcu_tools.gui.form_adapter import Form, FormContext
from zcu_tools.program.v2 import Pulse, Readout, Reset

from zcu_lab.v2.support.measure.ctx_helpers import source, t1_initial_time
from zcu_lab.v2.support.measure.seed_metadata import (
    pulse_readout_seed_metadata,
)


class CPMGInput(ConfigBase):
    """Captured pulses, pi-pulse counts and a shared total-time window in us."""

    reset: Reset.Cfg | None = None
    pi2_pulse: Pulse.Cfg
    pi_pulse: Pulse.Cfg
    readout: Readout.Cfg
    count: Annotated[
        list[Annotated[int, Field(strict=True, ge=1)]],
        Field(min_length=1),
        FieldMeta(label="Pi pulse counts", unit="count"),
    ]
    detune_ratio: Annotated[
        float,
        FieldMeta(
            label="Detune ratio (fringes/step)",
            description="Enter the number of fringes per total-time step for the final-pulse phase ramp.",
            decimals=3,
        ),
    ] = 0.0
    min_length_us: Annotated[
        float,
        Field(gt=0, allow_inf_nan=False),
        FieldMeta(
            label="Minimum time",
            unit="µs",
            description=(
                "Enter the shortest total evolution time (µs), using the pulse "
                "durations from the π/2 and π calibrations."
            ),
        ),
    ] = 1.0
    max_length_us: Annotated[
        float,
        Field(gt=0, allow_inf_nan=False),
        FieldMeta(label="Maximum time", unit="µs"),
    ] = 100.0
    length_points: Annotated[int, Field(ge=2), FieldMeta(label="Time points")] = 101
    reps: Annotated[
        int,
        FieldMeta(
            label="Reps", unit="count", description="Number of repetitions per round."
        ),
    ] = 1
    rounds: Annotated[
        int,
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Number of software acquisition rounds.",
        ),
    ] = 1
    relax_delay: Annotated[
        float,
        FieldMeta(
            label="Relax delay",
            unit="µs",
            decimals=3,
            description="Relaxation delay after each repetition.",
        ),
    ] = 1.0
    earlystop_snr: Annotated[float | None, FieldMeta(label="Early-stop SNR")] = None

    @model_validator(mode="after")
    def validate_window(self) -> "CPMGInput":
        """Reject reversed or empty windows before converting to a run cfg."""
        if self.max_length_us <= self.min_length_us:
            raise ValueError("Maximum time must exceed minimum time")
        return self


def make_form(ctx: FormContext) -> Form[CPMGInput]:
    """Build CPMG counts, shared time window and fixed-capture module defaults."""
    return Form(
        CPMGInput,
        tree={
            "reset": Slot("$qubit.module.reset"),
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
            "count": LogPoints(max=16, points=5, include_zero=False),
            # ADR-0073: Use the fixed Open/Reset capture, not later count edits.
            # The extra 0.008 us keeps neighboring pulses apart after their starts
            # and lengths round to the clocks. Without it they touch and can overlap.
            "min_length_us": Expr(
                "16 * ($qubit.module.x90.waveform.length + "
                "$qubit.module.x180.waveform.length + 0.008)"
            ),
            "detune_ratio": 0.1,
            "relax_delay": t1_initial_time(ctx.parameters, multiplier=5),
            "reps": 1000,
            "rounds": 10,
        },
    ).with_seed_metadata(
        {
            ("min_length_us",): FieldMeta(
                description=(
                    "Open/Reset seeds the shortest evolution time from the captured "
                    "$qubit.module.x90.waveform.length and "
                    "$qubit.module.x180.waveform.length (µs)."
                )
            )
        }
    )
