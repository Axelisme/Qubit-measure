"""Importable inputs for guard gain sweeps and shaped fallback regressions.

These builders vary physical inputs only, never production guards. Gain scale
is a public admission-axis coordinate for common_frame and shaped_sambe, not
an observation of their private coherent/convergence indicators. No linear or
globally monotone relation between that coordinate and density error is assumed.
"""

from dataclasses import replace

import numpy as np
from zcu_tools.simulate.evolution import EnvelopeSpec

from .accuracy_cases import (
    AccuracyCase,
    coherent_source,
    drive_track,
    linear_drive_model,
    timeline,
)
from .guard_edge_cases import guard_edge_case

# Scale=1 is covered by the guard-edge matrix for common_frame/shaped_sambe.
# Single-tone sweeps retain the original phase-edge input, not the kappa2 edge.
SCALED_SAMPLES = (
    ("single_tone_rwa", 0.05, None),
    ("single_tone_rwa", 0.1, None),
    ("single_tone_rwa", 0.2, None),
    ("single_tone_rwa", 0.3, None),
    ("single_tone_rwa", 0.4, None),
    ("single_tone_rwa", 0.5, None),
    ("single_tone_rwa", 0.6, None),
    ("single_tone_rwa", 0.7, None),
    ("single_tone_rwa", 0.8, None),
    ("single_tone_rwa", 0.9, None),
    ("common_frame", 0.05, None),
    ("common_frame", 0.1, None),
    ("common_frame", 0.2, None),
    ("common_frame", 0.3, None),
    ("common_frame", 0.4, None),
    ("common_frame", 0.5, None),
    ("common_frame", 0.6, None),
    ("common_frame", 0.7, None),
    ("common_frame", 0.8, None),
    ("common_frame", 0.9, None),
    ("shaped_sambe", 0.05, 0.006976190290283084),
    ("shaped_sambe", 0.1, 0.013939786732875038),
    ("shaped_sambe", 0.2, 0.009994325894870235),
    ("shaped_sambe", 0.3, 0.003890045479847463),
    ("shaped_sambe", 0.4, 0.005218876551386592),
    ("shaped_sambe", 0.5, 0.00522067773534268),
    ("shaped_sambe", 0.6, 0.0043120889572121545),
    ("shaped_sambe", 0.7, 0.005127072522687026),
    ("shaped_sambe", 0.8, 0.0030436859867629283),
    ("shaped_sambe", 0.9, 0.0027439229863831147),
    ("single_tone_rwa", 0.048593750000000005, None),
    ("single_tone_rwa", 0.04859765625, None),
    ("common_frame", 0.5242578124999999, None),
    ("common_frame", 0.524296875, None),
    ("shaped_sambe", 0.01431640625, None),
    ("shaped_sambe", 0.0143359375, 0.002000606697780786),
)


def scaled_edge_case(family: str, scale: float) -> AccuracyCase:
    """Multiply all gains of a fixed edge input by positive scale <= 1.

    Supported families are single_tone_rwa, common_frame and shaped_sambe.
    Duration, bath, phases, envelope and initial complex density stay unchanged.
    Each call owns a fresh ModelSource/history. Names encode every varied input.
    For single_tone_rwa the phase indicator is .05999994 * scale**2 rad.
    For the other two families only the public gain/admission bracket is known.
    """
    if family not in ("single_tone_rwa", "common_frame", "shaped_sambe"):
        raise ValueError(f"no gain sweep for {family}")
    if not 0 < scale <= 1:
        raise ValueError("scale must be in (0, 1]")
    if family == "single_tone_rwa":
        # Keep the original 8 ns non-diagonal phase-edge regression independent
        # of the 1 ns diagonal-drive kappa2 edge (ADR-0078).
        batch = timeline(2, 8.0)
        frequency = 0.6
        # Retained positive-frequency X/2 has norm .001 GHz.
        # phase = 2*pi*d*(gain*.001)^2/f = .05999994 rad < .06.
        gain = np.sqrt(0.06 * (1 - 1e-6) * frequency / (2 * np.pi * 8)) / 0.001
        case = AccuracyCase(
            "guard_edge/" + family,
            coherent_source(linear_drive_model()),
            replace(
                batch,
                tracks=(
                    drive_track(
                        batch, EnvelopeSpec("constant"), frequency=frequency, gain=gain
                    ),
                ),
            ),
            (family,),
        )
    else:
        case = guard_edge_case(family)
    tracks = tuple(
        replace(track, amplitude=track.amplitude * scale) for track in case.batch.tracks
    )
    return replace(
        case,
        name=f"guard_edge/sweep/{family}/scale={scale:.17g}",
        batch=replace(case.batch, tracks=tracks),
    )


def shaped_fallback_case(family: str) -> AccuracyCase:
    """Rebuild a fixed shaped fallback input for the requested family.

    - `single_tone_gate`: relaxation 1.0 /ns, duration 8 ns, peak drive
      about 0.01767766 GHz, and envelope samples [1, 1, 1].
    - `shaped_sambe`: relaxation 0.01 /ns, duration about 36.688 ns, peak
      drive 0.018 GHz, and envelope samples [0.8, 1, 0.8].

    Peak drive is gain times the envelope peak times the norm of X
    (0.002 GHz), without 2π. Samples are at the start, midpoint, and end.
    Both cases target a four-subsegment split proxy of 0.00999999, leaving
    a margin below 0.01 so rounding does not push the input past the limit.
    Each call owns a fresh source and history. Other families raise ValueError.
    """
    split_limit = 0.01
    split_target = split_limit * (1 - 1e-6)
    split_subsegments = 4
    drive_operator_norm_ghz = 0.002
    if family == "single_tone_gate":
        relaxation_per_ns, duration_ns = 1.0, 8.0
        peak_drive_ghz = np.sqrt(
            split_target * split_subsegments**2 / (relaxation_per_ns * duration_ns**3)
        )
        samples = np.ones(3, complex)
    elif family == "shaped_sambe":
        relaxation_per_ns, peak_drive_ghz = 0.01, 0.018
        duration_ns = float(
            np.cbrt(
                split_subsegments**2
                * split_target
                / (relaxation_per_ns * peak_drive_ghz**2)
            )
        )
        samples = np.array([0.8, 1, 0.8], complex)
    else:
        raise ValueError(f"no shaped fallback case for {family}")
    gain = peak_drive_ghz / drive_operator_norm_ghz
    dephasing_per_ns = relaxation_per_ns / 2
    model = replace(
        linear_drive_model(),
        rates_per_ns=np.array([[0.0, relaxation_per_ns], [0.0, 0.0]]),
        dephasing_per_ns=np.array([[0.0, dephasing_per_ns], [dephasing_per_ns, 0.0]]),
    )
    batch = timeline(2, duration_ns)
    envelope = EnvelopeSpec(
        "sampled", samples, np.array([0.0, duration_ns / 2, duration_ns])
    )
    return AccuracyCase(
        "shaped_fallback/" + family,
        coherent_source(model),
        replace(
            batch, tracks=(drive_track(batch, envelope, frequency=0.6, gain=gain),)
        ),
        (family,),
    )
