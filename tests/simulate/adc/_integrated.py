"""Synthetic integrated events shared by ADC and environment-budget checks."""

import numpy as np
from zcu_tools.simulate import adc


def model(rates=None, *, receiver=None):
    return adc.ReadoutModel(
        "integrated-paths",
        ("g", "e", "f"),
        np.array([[6.0, 6.1], [6.04, 6.1], [5.96, 6.1]]),
        6.0,
        np.array([0.04, 0.02]),
        np.array([0.16, 0.0]),
        np.zeros((3, 3)) if rates is None else rates,
        receiver=adc.Receiver(gain=100) if receiver is None else receiver,
    )


def batch(readout_model, *, shaped=False):
    envelope = (
        adc.PiecewiseLinearEnvelope(
            np.array([0, 15, 40.0]), np.array([0, 1 + 0.2j, 0.4], complex)
        )
        if shaped
        else None
    )
    pulse = adc.ReadoutPulse(5, 65, 0.8 + 0.2j, 6.007, 0.2, envelope)
    grids = (
        adc.SampleGrid(np.arange(-5, 86, 2, dtype=float), 6.003, 0.1),
        adc.SampleGrid(np.array([-5, 5, 10, 25, 45, 65, 85.0]), 6.003, 0.1),
    )
    return adc.ReadoutBatch(
        readout_model,
        ((adc.ReadoutEvent((pulse,), grids),),),
        np.array([0], dtype=np.int64),
    )


def prepare(populations, batches, *, reps):
    # Assert the new public capability at the existing ADC package seam, so a
    # missing implementation is a behaviour failure rather than an import error.
    factory = getattr(adc, "PreparedRawShots", None)
    assert factory is not None, "ADC must prepare deferred physical raw shots"
    return factory(adc.ProjectionReadout.unprojected(populations), batches, reps=reps)
