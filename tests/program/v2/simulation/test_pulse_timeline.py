"""Generator and ADC timing observed at the public acquisition boundary."""

import math

import numpy as np
import pytest
from zcu_tools.program.v2 import TimelineBuilder
from zcu_tools.program.v2.modules.pulse import PulseCfg
from zcu_tools.program.v2.modules.readout import PulseReadoutCfg
from zcu_tools.program.v2.modules.waveform import (
    ConstWaveformCfg,
    CosineWaveformCfg,
    DragWaveformCfg,
    FlatTopWaveformCfg,
    GaussWaveformCfg,
)
from zcu_tools.simulators.environment import white_noise

from tests.program._profiles import GEN_MAXV, TPROC_MHZ, load_soccfg
from tests.program._timing_expectations import generator_duration, tproc_ceil
from tests.program.v2.simulation.support import request_of
from tests.program.v2.simulation.time_observations import (
    envelope_times_us,
    time_us,
    times_us,
)


@pytest.mark.parametrize(
    "waveform",
    [
        ConstWaveformCfg(length=0.25),
        CosineWaveformCfg(length=0.25),
        GaussWaveformCfg(length=0.25, sigma=0.05),
        DragWaveformCfg(length=0.25, sigma=0.05, delta=200, alpha=0.5),
        FlatTopWaveformCfg(length=0.25, raise_waveform=CosineWaveformCfg(length=0.1)),
    ],
    ids=["const", "cosine", "gauss", "drag", "flat_top"],
)
def test_parallel_pulses_retain_envelopes_phase_and_separate_adc_duration(waveform):
    env = white_noise(
        load_soccfg(n_gens=2, n_readouts=2), std_adc=0, seed=4, routes=((0, 0), (1, 1))
    )
    pulse = PulseCfg(
        ch=1, nqz=1, freq=80, gain=-0.4, phase=37, waveform=waveform
    ).build("drive")
    readout = PulseReadoutCfg(
        gen_ch=0,
        ro_ch=0,
        nqz=1,
        freq=100,
        gain=0.1,
        waveform=ConstWaveformCfg(length=0.1),
        ro_length=0.5,
        trig_offset=0.02,
    ).build("readout")
    builder = TimelineBuilder(env.soccfg, reps=2)
    builder.timeline_inc(0.5)
    builder.fork("default", into="receiver")
    builder.emit(pulse)
    builder.timeline_inc(0.1, timeline="receiver")
    builder.emit(readout, timeline="receiver")
    builder.join("default", "receiver", into="default")
    builder.delay_by_timeline()
    prog = builder.build()
    try:
        prog.acquire(env.soc, progress=False)
    except ValueError as exc:
        pytest.fail(f"supported pulse/timing modules must acquire: {exc}")
    request = request_of(env)
    events = request.materialize_point(0).events
    drive = next(event for event in events if event.gen_ch == 1)
    receiver = next(event for event in events if event.gen_ch == 0)
    origin_cycles = tproc_ceil(env.soccfg, 0.5)
    receiver_cycles = origin_cycles + tproc_ceil(env.soccfg, 0.1)
    assert time_us(request.time_base, drive.start_ticks) == pytest.approx(
        origin_cycles / TPROC_MHZ
    )
    assert time_us(request.time_base, receiver.start_ticks) == pytest.approx(
        receiver_cycles / TPROC_MHZ
    )
    drive_end = max(
        time_us(request.time_base, e.start_ticks)
        + time_us(request.time_base, e.duration_ticks)
        for e in events
        if e.gen_ch == 1
    )
    assert drive_end - time_us(request.time_base, drive.start_ticks) == pytest.approx(
        float(generator_duration(env.soccfg, 0.25, 1)),
        # Flat-top's split ramps can trim a fabric cycle at each segment boundary.
        abs=2 / env.soccfg["gens"][1]["f_fabric"]
        if waveform.style == "flat_top"
        else 1e-9,
    )
    assert drive.gain == pytest.approx(-0.4, abs=1 / GEN_MAXV)
    assert drive.phase_deg == pytest.approx(37, abs=1e-5)
    assert (
        time_us(request.time_base, drive.phase_reference_ticks)
        == time_us(request.time_base, receiver.phase_reference_ticks)
        == 0
    )
    origin = math.ceil(0.5 * TPROC_MHZ) / TPROC_MHZ
    offset = math.ceil(0.1 * TPROC_MHZ) / TPROC_MHZ
    trigger = origin + round((offset + 0.02) * TPROC_MHZ) / TPROC_MHZ
    assert times_us(
        request.time_base, request.materialize_point(0).readouts[0].trigger_ticks
    )[0] == pytest.approx(trigger)
    assert request.readouts[0].samples == prog.ro_chs[0]["length"]
    assert request.readouts[0].samples / (
        1 / time_us(request.time_base, request.readouts[0].sample_period_ticks)
    ) > time_us(request.time_base, receiver.duration_ticks)
    assert drive.source == "drive"
    if waveform.style == "const":
        assert drive.envelope is None  # unity envelope, signed gain stays separate
    else:
        envelope = drive.envelope
        assert envelope is not None
        assert np.all(np.diff(envelope_times_us(request.time_base, envelope)) > 0)
        assert max(abs(v) for v in envelope.values) <= 1.001
        if waveform.style == "drag":
            assert (
                min(v.imag for v in envelope.values)
                < 0
                < max(v.imag for v in envelope.values)
            )
    assert request.materialize_point(0).events == events
    # Frozen request survives later mutation of its originating module cfg.
    if pulse.cfg is None:
        raise AssertionError("drive fixture must provide a configured pulse")
    pulse.cfg.gain = 0.9
    assert drive.gain < 0
