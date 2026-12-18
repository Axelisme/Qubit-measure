"""Photon-induced transitions outside the triggered-read interval."""

from contextlib import closing
from dataclasses import replace
from typing import Literal

import numpy as np
import pytest
from zcu_tools.device import DeviceManager
from zcu_tools.program.v2.simulation import IntegratedRound
from zcu_tools.simulate.adc import ADCRawShots, ProjectionChain, ProjectionReadout
from zcu_tools.simulate.evolution import EvolutionResult, PathDiagnostics
from zcu_tools.simulators.ftf.config import parse_ftf
from zcu_tools.simulators.ftf.environment import FTFSource

from tests.core._simulation import tick_array
from tests.program._profiles import profile_soccfg
from tests.simulators._engine import EngineDouble
from tests.simulators.ftf.config._data import ftf_document
from tests.simulators.ftf.environment._templates import (
    herald_template,
    request,
    snapshot,
    with_interval_control,
)

pytestmark = pytest.mark.sim


def _acquire_probe(
    case: Literal["probe", "ringdown", "between_reads"], *, coherent: bool = False
):
    base, readout = herald_template()
    probe, other, terminal, terminal_other = base.events
    terminal_start = tick_array(np.full(2, 0.75))
    probe = replace(
        probe,
        start_ticks=np.zeros(2, dtype=np.int64),
        duration_ticks=tick_array(np.full(2, 0.5)),
        frequency_mhz=np.full(2, 6200.0),
        gain=np.array([0.0, 8.0]),
        envelopes=(None,),
    )
    both, terminal_only = base.readouts
    if case != "probe":
        both = replace(
            both,
            trigger_ticks=np.column_stack((probe.start_ticks, terminal_start)),
            frequency_mhz=np.tile([6200.0, 6000.0], (2, 1)),
        )
    else:
        both = replace(
            both,
            trigger_ticks=terminal_start[:, None],
            frequency_mhz=both.frequency_mhz[:, 1:],
            phase_deg=both.phase_deg[:, 1:],
            generator_channels=both.generator_channels[:, 1:],
        )
    early = (probe, replace(other, active=np.zeros(2, dtype=bool)))
    if case == "between_reads":
        early = (
            replace(
                probe, duration_ticks=tick_array(np.full(2, 0.05)), gain=np.zeros(2)
            ),
            replace(probe, start_ticks=tick_array(np.full(2, 0.1))),
        )
    plan = replace(
        base,
        events=(
            *early,
            replace(terminal, start_ticks=terminal_start, gain=np.zeros(2)),
            replace(terminal_other, start_ticks=terminal_start, gain=np.zeros(2)),
        ),
        readouts=(both, replace(terminal_only, trigger_ticks=terminal_start[:, None])),
        duration_ticks=tick_array(np.full(2, 1.4)),
    )
    if case == "ringdown":
        # The control starts exactly at switch-off; its span sees only ringdown.
        plan = with_interval_control(plan, probe.duration_ticks, terminal_start)
    numeric = parse_ftf(ftf_document()).with_telemetry(enabled=False)
    chip = numeric.chip
    lossy = chip.model_copy(
        update={
            name: loop.model_copy(update={"q_cap": 100.0})
            for name, loop in (
                ("f1", chip.f1),
                ("coupler", chip.coupler),
                ("f2", chip.f2),
            )
        }
    )
    engine = EngineDouble()
    fixed = snapshot()
    with closing(
        FTFSource(
            numeric.model_copy(update={"chip": lossy}),
            DeviceManager(),
            soccfg=profile_soccfg("ftf"),
            readout=readout,
            engine=engine,
        )
    ) as source:
        if coherent:
            levels = len(source.model_facts(fixed).source.initial_density)
            psi = np.zeros(levels, dtype=np.complex128)
            psi[:2] = np.array([1, 1j]) / np.sqrt(2)
            density = np.outer(psi, psi.conj())
            engine.result = EvolutionResult(
                plan.points, np.repeat(density[None], 2, axis=0), PathDiagnostics()
            )
        result = source.open_acquire(request(templates=(plan,))).sample_round(fixed, 0)
    if not isinstance(result, IntegratedRound) or not isinstance(
        result.raw, ADCRawShots
    ):
        raise AssertionError("expected an integrated acquire with an ADC raw plan")
    return result.raw.prepared.readout, engine


def test_untriggered_probe_changes_terminal_populations():
    readout, _ = _acquire_probe("probe")
    assert isinstance(readout, ProjectionReadout)
    populations = readout.populations[0][:, 0]
    assert np.max(np.abs(populations[1] - populations[0])) > 1e-4


@pytest.mark.parametrize("case", ["ringdown", "between_reads"])
def test_light_after_the_herald_changes_departure(case):
    readout, _ = _acquire_probe(case)
    assert isinstance(readout, ProjectionChain)
    (departure,) = readout.departures
    np.testing.assert_array_equal(departure[0], np.eye(readout.initial.shape[-1]))
    assert 1 - departure[1, 0, 0] > 1e-4


def test_probe_preserves_density_validity_and_attenuates_coherence():
    _, engine = _acquire_probe("probe", coherent=True)
    # Raw ADC populations omit coherence. Observe the public Evolution handoff
    # at probe switch-off, before the free ringdown is evolved.
    (after_probe,) = [
        batch.initial_densities
        for _, batches in engine.calls
        for batch in batches
        if batch.start_ns is not None and np.allclose(batch.start_ns, 500.0)
    ]
    assert after_probe is not None and engine.result is not None
    dark, bright = after_probe
    np.testing.assert_array_equal(dark, engine.result.densities[0])
    np.testing.assert_allclose(bright, bright.conj().T, atol=1e-14)
    np.testing.assert_allclose(np.trace(bright), 1.0, atol=1e-14, rtol=0)
    assert np.linalg.eigvalsh(bright).min() >= -1e-14
    assert 0 < abs(bright[0, 1]) < abs(dark[0, 1]) - 1e-4
