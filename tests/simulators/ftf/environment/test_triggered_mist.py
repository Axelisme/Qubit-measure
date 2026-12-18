"""Triggered cavity drives change the population carried to the next read."""

from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
from zcu_tools.device import DeviceManager
from zcu_tools.program.v2.simulation import IntegratedRound
from zcu_tools.simulate.adc import ADCRawShots, ProjectionChain, jump_transfer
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
)

pytestmark = pytest.mark.sim


def test_mux_herald_carries_window_tail_transitions_to_the_next_read():
    base, readout = herald_template()
    herald, other, terminal, terminal_other = base.events
    terminal_start = tick_array(np.array([0.65, 0.65]))
    herald = replace(
        herald,
        start_ticks=np.zeros(2, dtype=np.int64),
        duration_ticks=tick_array(np.full(2, 0.5)),
        frequency_mhz=np.full(2, 6200.0),
        gain=np.array([0.0, 8.0]),
        envelopes=(None,),
    )
    both, terminal_only = base.readouts
    triggers = np.column_stack((np.zeros(2, dtype=np.int64), terminal_start))
    plan = replace(
        base,
        events=(
            herald,
            replace(
                other,
                start_ticks=herald.start_ticks,
                duration_ticks=herald.duration_ticks,
                frequency_mhz=np.full(2, 6280.0),
                gain=np.zeros(2),
            ),
            replace(terminal, start_ticks=terminal_start, gain=np.zeros(2)),
            replace(terminal_other, start_ticks=terminal_start, gain=np.zeros(2)),
        ),
        readouts=(
            replace(
                both,
                samples=650,
                trigger_ticks=triggers,
                frequency_mhz=np.tile([6200.0, 6000.0], (2, 1)),
            ),
            replace(terminal_only, trigger_ticks=terminal_start[:, None]),
        ),
        duration_ticks=tick_array(np.full(2, 1.4)),
    )
    numeric = parse_ftf(ftf_document()).with_telemetry(enabled=False)
    chip = numeric.chip
    # Increase capacitive loss in the synthetic device to resolve the tail
    # population separately from vacuum relaxation in the same interval.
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
    with closing(
        FTFSource(
            numeric.model_copy(update={"chip": lossy}),
            DeviceManager(),
            soccfg=profile_soccfg("ftf"),
            readout=readout,
            engine=EngineDouble(),
        )
    ) as source:
        result = source.open_acquire(request(templates=(plan,))).sample_round(
            snapshot(), 0
        )
    if not isinstance(result, IntegratedRound) or not isinstance(
        result.raw, ADCRawShots
    ):
        raise AssertionError("expected an integrated acquire with an ADC raw plan")
    chain = result.raw.prepared.readout
    assert isinstance(chain, ProjectionChain)
    (transition,) = chain.transitions
    at_next_read = np.einsum("pi,pij->pj", chain.initial, transition)
    dc_only = chain.initial @ jump_transfer(chain.rates_per_ns, 650.0)
    np.testing.assert_array_equal(at_next_read[0], dc_only[0])
    assert np.max(np.abs(at_next_read[1] - dc_only[1])) > 1e-4
