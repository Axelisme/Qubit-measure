"""Triggered cavity drives change the population carried to the next read."""

from contextlib import closing
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.device import DeviceManager
from zcu_tools.program.v2.simulation import IntegratedRound
from zcu_tools.simulate.adc import (
    ADCRawShots,
    ProjectionChain,
    ProjectionReadout,
    ReadoutPulse,
    cavity_photons,
    jump_transfer,
)
from zcu_tools.simulate.boundary import TimelineTemplate
from zcu_tools.simulate.numeric_cache import NumericCache
from zcu_tools.simulate.photon_transitions import PhotonTable
from zcu_tools.simulators.ftf.config import parse_ftf
from zcu_tools.simulators.ftf.environment import (
    FTFModelFacts,
    FTFReadoutConfig,
    FTFSource,
    plan_template,
)
from zcu_tools.simulators.ftf.physics import photon_model, transfer_from_rates

from tests.core._simulation import TIME_BASE, tick_array
from tests.program._profiles import profile_soccfg
from tests.simulators._engine import EngineDouble
from tests.simulators.ftf.config._data import ftf_document
from tests.simulators.ftf.environment._templates import (
    herald_template,
    request,
    snapshot,
)

pytestmark = pytest.mark.sim


def _lossy_settings():
    numeric = parse_ftf(ftf_document()).with_telemetry(enabled=False)
    chip = numeric.chip
    # Resolve drive-induced population changes in the synthetic device.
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
    return numeric.model_copy(update={"chip": lossy})


def _terminal_template(
    gains: tuple[float, ...], *, second_tone: bool = False
) -> tuple[TimelineTemplate, FTFReadoutConfig]:
    base, config = herald_template()
    pulse = base.events[0]
    read = base.readouts[0]
    n = len(gains)
    zeros = np.zeros(n, dtype=np.int64)
    frequency = 5940.0 if second_tone else 6200.0
    pulse = replace(
        pulse,
        start_ticks=zeros,
        duration_ticks=tick_array(np.full(n, 0.48)),
        frequency_mhz=np.full(n, frequency),
        phase_deg=np.zeros(n),
        gain=np.array(gains),
        envelopes=(None,),
        envelope_index=zeros,
        active=np.ones(n, dtype=bool),
        phase_reference_ticks=0,
    )
    events = (pulse,)
    if second_tone:
        # A 125 MHz beat completes exactly 60 cycles before switch-off. The
        # phase reversal changes whether the leftover fields add or cancel.
        other = replace(
            pulse, frequency_mhz=np.full(n, 6065.0), phase_deg=np.array([0.0, 180.0])
        )
        events += (other,)
    read = replace(
        read,
        samples=1501,
        trigger_ticks=zeros[:, None],
        frequency_mhz=np.full((n, 1), frequency),
        phase_deg=np.zeros((n, 1)),
        generator_channels=np.full((n, 1), pulse.gen_ch, dtype=np.int64),
    )
    return (
        TimelineTemplate(np.arange(n), events, (read,), tick_array(np.full(n, 1.6))),
        config,
    )


def _read_populations(source: FTFSource, plan: TimelineTemplate) -> NDArray[np.float64]:
    acquire = replace(
        request(templates=(plan,)),
        loop_dims=(3, len(plan.points)),
        point_dims=(len(plan.points),),
        readouts=(plan.readouts[0].window_at(0, gen_ch=plan.events[0].gen_ch),),
    )
    result = source.open_acquire(acquire).sample_round(snapshot(), 0)
    if not isinstance(result, IntegratedRound) or not isinstance(
        result.raw, ADCRawShots
    ):
        raise AssertionError("expected an integrated acquire with an ADC raw plan")
    readout = result.raw.prepared.readout
    assert isinstance(readout, ProjectionReadout)
    return readout.populations[0][:, 0]


def _reference_transfer(
    facts: FTFModelFacts,
    tables: tuple[PhotonTable, PhotonTable],
    tones: tuple[ReadoutPulse, ...],
    interval: tuple[float, float],
) -> NDArray[np.float64]:
    # A 1/32 ns midpoint grid resolves the drive beat and the residual field.
    start, stop = interval
    edges = np.linspace(start, stop, round((stop - start) * 32) + 1)
    widths = np.diff(edges)
    photons = cavity_photons(facts.readout, tones, edges[:-1] + widths / 2)
    r1, r2 = tables
    rates = r1.integrated_rates(photons[..., 0], widths) + r2.integrated_rates(
        photons[..., 1], widths
    )
    return transfer_from_rates(rates)


def _reference_tables(facts: FTFModelFacts) -> tuple[PhotonTable, PhotonTable]:
    return (
        PhotonTable(photon_model(facts.joint, facts.resonators, 0)),
        PhotonTable(photon_model(facts.joint, facts.resonators, 1)),
    )


def test_comparable_mux_fields_match_coherent_ringdown():
    template_plan, config = _terminal_template((25.0, 25.0), second_tone=True)
    numeric = _lossy_settings()
    board = profile_soccfg("ftf")
    with closing(
        FTFSource(
            numeric,
            DeviceManager(),
            soccfg=board,
            readout=config,
            engine=EngineDouble(),
        )
    ) as source:
        facts = source.model_facts(snapshot())
        actual = _read_populations(source, template_plan)
    plan = plan_template(
        numeric,
        snapshot(),
        template_plan,
        time_base=TIME_BASE,
        soccfg=board,
        readout=config,
        facts=facts,
    )
    tables = _reference_tables(facts)
    expected = [
        _reference_transfer(facts, tables, tones, (0.0, 750.0))[0]
        for tones in plan.terminal_pulses
    ]
    np.testing.assert_allclose(actual, expected, atol=3e-4, rtol=0)
    # The incoherent sum can be close in absolute population, but predicts
    # no effect from reversing one tone's phase. Resolve the phase contrast.
    phase_effect = expected[1] - expected[0]
    scale = float(np.max(np.abs(phase_effect)))
    assert scale > 1e-7
    np.testing.assert_allclose(
        (actual[1] - actual[0]) / scale, phase_effect / scale, atol=0.12, rtol=0
    )


def test_terminal_single_tone_is_independent_of_the_gain_sweep():
    alone, config = _terminal_template((1.0,))
    sweep, _ = _terminal_template((1.0, 8.0))
    reverse, _ = _terminal_template((8.0, 1.0))
    with closing(
        FTFSource(
            _lossy_settings(),
            DeviceManager(),
            soccfg=profile_soccfg("ftf"),
            readout=config,
            engine=EngineDouble(),
        )
    ) as source:
        expected = _read_populations(source, alone)[0]
        np.testing.assert_array_equal(_read_populations(source, sweep)[0], expected)
        np.testing.assert_array_equal(_read_populations(source, reverse)[1], expected)


def _herald_plan() -> tuple[TimelineTemplate, FTFReadoutConfig]:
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
    return plan, readout


@pytest.mark.parametrize("case", ["single", "herald", "untriggered"])
@pytest.mark.parametrize("mode", ["integrated", "decimated"])
def test_disk_reuse_preserves_every_seeded_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case, mode
) -> None:
    if case == "single":
        plan, readout = _terminal_template((0.0, 8.0))
    else:
        plan, readout = _herald_plan()
        if case == "untriggered":
            # Keep the bright pulse, but only trigger the terminal receiver.
            plan = replace(plan, readouts=plan.readouts[1:])
    acquire = request(mode, templates=(plan,))
    numeric = _lossy_settings()
    monkeypatch.setenv("ZCU_TOOLS_CACHE_DIR", str(tmp_path))
    # Identical samples would also pass if pre-screening skipped every table.
    reads: list[bool] = []
    lookup = NumericCache.get

    def record(cache: NumericCache, key: bytes) -> bytes | None:
        data = lookup(cache, key)
        reads.append(data is not None)
        return data

    monkeypatch.setattr(NumericCache, "get", record)
    outputs = []
    for setting in ("off", "on", "on"):
        monkeypatch.setenv("ZCU_TOOLS_SIM_CACHE", setting)
        reads.clear()
        with closing(
            FTFSource(
                numeric,
                DeviceManager(),
                soccfg=profile_soccfg("ftf"),
                readout=readout,
                engine=EngineDouble(),
            )
        ) as source:
            result = source.open_acquire(acquire).sample_round(snapshot(), 0)
            if isinstance(result, IntegratedRound):
                raw = result.raw.materialize(acquire.reps, acquire.avg_level)
                arrays = [
                    result.statistics.state_counts,
                    *(channel.sums for channel in result.statistics.channels),
                    *(raw[channel] for channel in sorted(raw)),
                ]
            else:
                arrays = [channel.iq for channel in result.channels]
            outputs.append([array.tobytes() for array in arrays])
        if setting == "on":
            assert reads and all(hit == (len(outputs) == 3) for hit in reads)
    assert outputs[0] == outputs[1] == outputs[2]


def test_mux_herald_carries_window_tail_transitions_to_the_next_read():
    plan, readout = _herald_plan()
    numeric = _lossy_settings()
    board = profile_soccfg("ftf")
    with closing(
        FTFSource(
            numeric,
            DeviceManager(),
            soccfg=board,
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

    # Vacuum jumps continue to the next read on the dark point. The bright
    # point interrupts them for the kick at the last ADC sample, 1 ns earlier.
    (free_ns,) = chain.free_ns
    np.testing.assert_allclose(free_ns, [650.0, 649.0], atol=1e-10, rtol=0)
