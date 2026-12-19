"""Public compiled-template planning, without evolving or constructing an ADC."""

import importlib
from dataclasses import replace

import numpy as np
import pytest

from tests.core._simulation import TIME_BASE, ticks
from tests.simulators.single_fluxonium.environment._inputs import (
    settings,
    slot,
    snapshot,
    template,
)


def test_plan_preserves_complete_timeline_and_filtered_flux() -> None:
    planner = importlib.import_module(
        "zcu_tools.simulators.single_fluxonium.environment.template"
    )
    plan = planner.plan_template(
        settings(), snapshot(), template(), time_base=TIME_BASE
    )
    batch = plan.batch
    np.testing.assert_array_equal(batch.points, [0, 3])
    np.testing.assert_array_equal(batch.end_ns, [16, 16])
    assert len(batch.tracks) == 1
    track = batch.tracks[0]
    assert track.port == "mw"
    np.testing.assert_array_equal(track.start_ns, [2, 2])
    np.testing.assert_array_equal(track.duration_ns, [6, 6])
    np.testing.assert_array_equal(track.frequency_ghz, [0.25, 0.25])
    np.testing.assert_allclose(track.phase_rad, [np.pi / 2, np.pi / 2])
    np.testing.assert_array_equal(track.amplitude, [-0.2, -0.2])
    assert batch.flux.level.shape[1] == 1
    np.testing.assert_array_equal(batch.flux.level[batch.flux.offsets[:-1]], [[0], [0]])
    waveform = batch.flux_waveform
    assert waveform is not None
    times = waveform.time_ns[: waveform.offsets[1]]
    values = waveform.flux[: waveform.offsets[1], 0]
    # Analytic first-order step: delayed turn-on at 2 ns, switch-off at 10 ns.
    assert np.interp(4, times, values) == pytest.approx(0.5 + 0.1 * (1 - np.exp(-1)))
    assert np.interp(16, times, values) == pytest.approx(
        0.5 + 0.1 * (1 - np.exp(-4)) * np.exp(-3)
    )
    assert plan.readout.pulses[0][0].start_ns == 16
    assert plan.readout.pulses[0][0].amplitude == 1
    np.testing.assert_array_equal(plan.readout.grids[0][0].times_ns, [18, 19, 20, 21])
    # Detached plan arrays do not change when borrowed template storage changes.
    original = template()
    detached = planner.plan_template(
        settings(), snapshot(), original, time_base=TIME_BASE
    )
    original.events[0].gain[:] = 0.9
    np.testing.assert_array_equal(detached.batch.tracks[0].amplitude, [-0.2, -0.2])


def test_fast_flux_uses_the_carrier_time_reference_before_line_delay() -> None:
    planner = importlib.import_module(
        "zcu_tools.simulators.single_fluxonium.environment.template"
    )
    config = settings()
    assert config.flux_line is not None
    config = config.model_copy(
        update={"flux_line": config.flux_line.model_copy(update={"tau_ns": 0})}
    )
    original = template()
    # At source onset (4 ns), advance a quarter cycle from 2 ns. The
    # 2 ns line delay moves the waveform but does not advance its phase.
    flux = replace(
        slot(2, 4, 8, frequency_mhz=125, phase_deg=90, gain=0.5),
        phase_reference_ticks=ticks(0.002),
    )
    original = replace(original, events=(original.events[0], flux, original.events[2]))
    plan = planner.plan_template(config, snapshot(), original, time_base=TIME_BASE)
    waveform = plan.batch.flux_waveform
    assert waveform is not None
    times = waveform.time_ns[: waveform.offsets[1]]
    values = waveform.flux[: waveform.offsets[1], 0]
    assert values[np.searchsorted(times, 6.0)] == pytest.approx(0.4)
    assert values[np.searchsorted(times, 10.0)] == pytest.approx(0.6)


def test_ideal_flux_platforms_use_levels_without_artificial_ramps() -> None:
    planner = importlib.import_module(
        "zcu_tools.simulators.single_fluxonium.environment.template"
    )
    config = settings()
    if config.flux_line is None:
        raise AssertionError("pulsed fixture requires a bound fast-flux line")
    config = config.model_copy(
        update={"flux_line": config.flux_line.model_copy(update={"tau_ns": 0})}
    )
    original = template()
    flux_event = replace(original.events[1], active=np.array([True, False]))
    original = replace(
        original, events=(original.events[0], flux_event, original.events[2])
    )
    plan = planner.plan_template(config, snapshot(), original, time_base=TIME_BASE)
    assert plan.batch.flux_waveform is None
    flux = plan.batch.flux
    np.testing.assert_array_equal(flux.offsets, [0, 3, 4])
    np.testing.assert_array_equal(flux.start_ns, [0, 2, 10, 0])
    np.testing.assert_array_equal(flux.level[:, 0], [0, 100, 0, 0])
