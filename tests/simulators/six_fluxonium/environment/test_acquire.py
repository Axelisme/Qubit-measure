"""Six independent physical cavities through the normal compiled acquire seam."""

import warnings
from contextlib import contextmanager

import numpy as np
import pytest
from zcu_tools.cfg_model import MuxReadoutTone
from zcu_tools.program.v2 import TimelineBuilder
from zcu_tools.program.v2.modules.pulse import PulseCfg
from zcu_tools.program.v2.modules.readout import (
    MuxReadoutCfg,
    PulseReadout,
    PulseReadoutCfg,
)
from zcu_tools.program.v2.modules.waveform import ConstWaveformCfg
from zcu_tools.program.v2.simulation import IntegratedRound, SimulationBinding
from zcu_tools.simulate.boundary import RoundRequest
from zcu_tools.simulate.evolution import EvolutionResult, PathDiagnostics
from zcu_tools.simulate.fluxonium import DispersiveResonator, SingleFluxoniumModel
from zcu_tools.simulators.six_fluxonium.config import parse_six_fluxonium
from zcu_tools.simulators.six_fluxonium.environment import runtime, six_fluxonium
from zcu_tools.simulators.six_fluxonium.environment.routing import route_request

from tests.program._profiles import load_mux_soccfg, profile_soccfg
from tests.program._timeline import compile_modules
from tests.program.v2.simulation.support import request_of
from tests.simulators._sources import six_engines as six_engines
from tests.simulators.six_fluxonium.config._data import six_document

pytestmark = [pytest.mark.sim, pytest.mark.usefixtures("six_engines")]
FREQUENCIES = np.array([6800, 6925, 7050, 7175, 7300, 7425])


@contextmanager
def environment(document=None, *, soccfg=None):
    try:
        env = six_fluxonium(
            parse_six_fluxonium(six_document() if document is None else document),
            soccfg=profile_soccfg("six_fluxonium") if soccfg is None else soccfg,
        )
    except (NotImplementedError, ValueError) as error:
        pytest.fail(
            "six independent physical models must accept local and coil material "
            f"and assemble a working acquire environment: {error}"
        )
    try:
        yield env
    finally:
        env.close()


def mux_program(
    env, *, order=(4, 1, 5, 0, 3, 2), cavities=(2, 5, 0, 4, 1, 3), drive=None
):
    readout = MuxReadoutCfg(
        gen_ch=0,
        nqz=1,
        mixer_freq=7100,
        length=0.064,
        ro_length=0.026,
        tones=[
            MuxReadoutTone(
                ro_ch=ch, freq=float(FREQUENCIES[cavity]), gain=0.04 + 0.01 * ch
            )
            for ch, cavity in zip(order, cavities, strict=True)
        ],
    )
    modules = [] if drive is None else [drive.build("drive")]
    return compile_modules(
        env.soccfg,
        modules=[*modules, readout.build("mux")],
        reps=256,
    )


def pulse_program(env, frequencies, *, reps=256):
    frequencies = [float(frequency) for frequency in frequencies]
    builder = TimelineBuilder(env.soccfg, reps=reps)
    freq = builder.add_table_sweep("axis", frequencies)
    readout = PulseReadoutCfg(
        gen_ch=13,
        ro_ch=6,
        nqz=1,
        freq=float(frequencies[0]),
        gain=0.1,
        waveform=ConstWaveformCfg(length=0.064),
        ro_length=0.026,
    )
    builder.emit(PulseReadout("pulse", readout, freq=freq))
    builder.delay_by_timeline()
    return builder.build()


def scalar_cavity_means(env, channel, cavity_indices):
    """Closed scalar vacuum-cavity response, independent of the ADC solver."""
    request = request_of(env)
    result = np.empty((len(cavity_indices), 2))
    for point, cavity in enumerate(cavity_indices):
        timeline = request.materialize_point(point)
        window = next(w for w in timeline.readouts if w.channel == channel)
        tone = next(
            e
            for e in timeline.events
            if e.gen_ch in (0, 13)
            and abs(e.frequency_mhz - window.frequency_mhz[0]) < 0.001
        )
        times = request.time_base.ns(
            window.trigger_ticks[0]
            - tone.start_ticks
            + np.arange(window.samples, dtype=np.int64) * window.sample_period_ticks
        )
        pole = (
            np.pi * 0.001
            + 2j * np.pi * (FREQUENCIES[cavity] - tone.frequency_mhz) / 1000
        )
        # External kappa/(2*pi)=1 MHz, no internal loss, field calibration=10.
        emitted = (
            10
            * tone.gain
            * (1 - np.pi * 0.002 / (2 * pole) * (1 - np.exp(-pole * times)))
        )
        phase = np.exp(1j * np.deg2rad(window.phase_deg[0] - tone.phase_deg))
        expected = 10000 * np.conj(emitted).sum() * phase / window.samples
        result[point] = [expected.real, expected.imag]
    return result


def test_six_tones_follow_frequency_not_adc_or_declaration_order_and_keep_raw():
    with environment() as env:
        order, cavities = (4, 1, 5, 0, 3, 2), (2, 5, 0, 4, 1, 3)
        program = mux_program(env, order=order, cavities=cavities)
        average = program.acquire(env.soc, progress=False)
        assert average is not None and len(average) == 6
        for result, channel, cavity in zip(average, order, cavities, strict=True):
            np.testing.assert_allclose(
                np.asarray(result).reshape(-1, 2),
                scalar_cavity_means(env, channel, [cavity]),
                atol=0.03,
                rtol=1e-5,
            )
        request = request_of(env)
        # First materialization occurs after another acquisition and backend close.
        mux_program(env).acquire(env.soc, progress=False)
    raw = program.get_raw()
    assert raw is not None and len(raw) == 6
    for value, result, window in zip(raw, average, request.readouts, strict=True):
        assert value.shape == (256, 1, 2) and value.dtype == np.int64
        # Raw rounds one integrated sum to int64, at most 0.5 ADC sums.
        # Divide by samples, then allow the direct mean's 0.03 ADC units.
        np.testing.assert_allclose(
            value.mean(axis=0) / window.samples,
            result,
            atol=0.5 / window.samples + 0.03,
            rtol=1e-5,
        )
    retained = program.get_raw()
    if retained is None:
        raise AssertionError("completed acquire must retain materialized shots")
    for value, expected in zip(retained, raw, strict=True):
        np.testing.assert_array_equal(value, expected)


def test_mux_acquire_warns_only_for_the_over_limit_cavity(monkeypatch):
    # The production calibration is an environment constant, not a YAML option.
    fractions = {f"Q{index}": (1e-6,) if index == 3 else () for index in range(1, 7)}
    monkeypatch.setattr(runtime, "SIX_READOUT_LIMIT_FRACTIONS", fractions)
    document = six_document()
    for name in ("Q2", "Q3"):
        document["qubits"][name]["readout"]["resonator"]["charge_coefficient_ghz"] = (
            0.03
        )
    with environment(document) as env:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = mux_program(env).acquire(env.soc, progress=False, rounds=2)
        assert result is not None and len(result) == 6
    limits = [
        str(item.message)
        for item in caught
        if item.category is UserWarning and "n_max=" in str(item.message)
    ]
    assert len(limits) == 1
    assert "Q3" in limits[0] and "level 0" in limits[0]
    assert not any(f"Q{index}" in limits[0] for index in (1, 2, 4, 5, 6))


@pytest.mark.parametrize("population", [0.009, 0.011])
def test_pulse_acquire_counts_only_occupied_over_limit_levels(population, six_engines):
    document = six_document()
    document["qubits"]["Q1"]["readout"]["resonator"].update(
        charge_coefficient_ghz=0.03, kappa_external_mhz=0.0001
    )
    # The synthetic Q1 uses 0.25 local plus 0.15 coil flux. A narrow tone
    # resonant with level 1 exceeds only that level's limit.
    model = SingleFluxoniumModel(
        (4.0, 1.0, 1.0), 0.4, cutoff=12, retained_levels=4, temperature_k=0.0
    )
    resonator = DispersiveResonator(6.8, 0.03, 2 * np.pi * 1e-7)
    frequency = model.readout_frequencies_ghz(resonator)[1] * 1000
    with environment(document) as env:
        six_engines[0].result = EvolutionResult(
            np.array([0]),
            np.diag([1 - population, population, 0.0, 0.0])[None].astype(complex),
            PathDiagnostics(),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            assert (
                pulse_program(env, [frequency]).acquire(env.soc, progress=False)
                is not None
            )
    limits = [
        str(item.message)
        for item in caught
        if item.category is UserWarning and "n_max=" in str(item.message)
    ]
    assert len(limits) == int(population >= 0.01)
    if limits:
        assert "Q1" in limits[0] and "level 1" in limits[0]


def test_mux_acquire_with_two_retained_levels():
    document = six_document()
    for qubit in document["qubits"].values():
        qubit["numerics"]["truncation"] = {"native_cutoff": 12, "levels": 2}
    with environment(document) as env:
        result = mux_program(env).acquire(env.soc, progress=False)
    assert result is not None and len(result) == 6


def test_single_pulse_sweep_visits_all_six_cavities_per_point():
    frequencies = np.array([f + offset for f in FREQUENCIES for offset in (-10, 0, 10)])
    with environment() as env:
        program = pulse_program(env, frequencies)
        average = program.acquire(env.soc, progress=False)
        assert average is not None and len(average) == 1
        expected = scalar_cavity_means(env, 6, np.repeat(np.arange(6), 3))
        np.testing.assert_allclose(
            np.asarray(average[0]).reshape(-1, 2), expected, atol=0.03, rtol=1e-5
        )
        raw = program.get_raw()
        assert raw is not None and raw[0].shape == (256, 18, 1, 2)


def test_decimated_channels_keep_declared_order_and_companion_sums():
    with environment() as env:
        program = mux_program(env)
        traces = program.acquire_decimated(env.soc, progress=False)
        raw = program.get_raw()
        assert traces is not None and raw is not None and len(traces) == len(raw) == 6
        for channel, (trace, accumulated) in enumerate(zip(traces, raw, strict=True)):
            values = np.asarray(trace)
            assert values.shape[0] == 256, channel
            np.testing.assert_allclose(
                accumulated.reshape(256, 2),
                values.reshape(256, -1, 2).sum(axis=1),
                atol=(values.shape[-2] + 1) / 2,
                rtol=0,
            )


def wired_program(env, settings, kind, *, driven):
    qubit = settings.qubits.Q3
    drive = PulseCfg(
        ch=qubit.drive_line.gen_ch,
        nqz=1,
        freq=580,
        gain=0.2 if driven else 0.0,
        waveform=ConstWaveformCfg(length=0.064),
    )
    if kind == "mux":
        readout = MuxReadoutCfg(
            gen_ch=settings.mux_gen_ch,
            nqz=1,
            mixer_freq=7100,
            length=0.064,
            ro_length=0.026,
            tones=[MuxReadoutTone(ro_ch=qubit.readout.adc.ro_ch, freq=7050, gain=0.05)],
        )
    else:
        readout = PulseReadoutCfg(
            gen_ch=settings.pulse_gen_ch,
            ro_ch=settings.pulse_ro_ch,
            nqz=1,
            freq=7050,
            gain=0.05,
            waveform=ConstWaveformCfg(length=0.064),
            ro_length=0.026,
        )
    return compile_modules(
        env.soccfg,
        modules=[drive.build("drive"), readout.build("readout")],
        reps=8,
    )


@pytest.mark.parametrize("kind", ["mux", "pulse"])
def test_caller_wiring_preserves_driven_cavity_and_receiver_acquisition(kind):
    document = six_document()
    for qubit in document["qubits"].values():
        qubit["dc_bias"]["offset"] = -0.35 * qubit["dc_bias"]["period"]
        qubit["readout"]["resonator"]["charge_coefficient_ghz"] = 0.03
    document["qubits"]["Q3"]["readout"]["adc"]["gain"] = 20000
    settings = parse_six_fluxonium(document)
    # Compare noiseless traces: renumbering the ADC deliberately changes the
    # rounding-noise draw in compact integrated acquisition, not the wiring.
    with environment(document) as env:
        idle = wired_program(env, settings, kind, driven=False).acquire_decimated(
            env.soc, progress=False
        )
        expected = wired_program(env, settings, kind, driven=True).acquire_decimated(
            env.soc, progress=False
        )
    assert idle is not None and expected is not None

    channels = (5, 2, 7, 1, 4, 0)
    document.update(mux_gen_ch=7, pulse_gen_ch=14, pulse_ro_ch=3)
    for index, qubit in enumerate(document["qubits"].values()):
        qubit["drive_line"]["gen_ch"] = index + 8
        qubit["readout"]["drive"]["gen_ch"] = 7
        qubit["readout"]["adc"]["ro_ch"] = channels[index]
    remapped = parse_six_fluxonium(document)
    board = load_mux_soccfg(15, 8, gen_ch=7, ro_chs=channels)
    with environment(document, soccfg=board) as env:
        actual_idle = wired_program(
            env, remapped, kind, driven=False
        ).acquire_decimated(env.soc, progress=False)
        actual = wired_program(env, remapped, kind, driven=True).acquire_decimated(
            env.soc, progress=False
        )
    assert actual_idle is not None and actual is not None
    np.testing.assert_allclose(actual_idle[0], idle[0], rtol=0, atol=1e-8)
    np.testing.assert_allclose(actual[0], expected[0], rtol=0, atol=1e-8)


def test_drive_is_routed_only_to_its_own_cavity():
    document = six_document()
    for q in document["qubits"].values():
        q["dc_bias"]["offset"] = -0.35 * q["dc_bias"]["period"]
        q["readout"]["resonator"]["charge_coefficient_ghz"] = 0.03
    with environment(document) as env:
        baseline = mux_program(
            env, order=(0, 1, 2, 3, 4, 5), cavities=(0, 1, 2, 3, 4, 5)
        ).acquire(env.soc, progress=False)
        driven = mux_program(
            env,
            order=(0, 1, 2, 3, 4, 5),
            cavities=(0, 1, 2, 3, 4, 5),
            drive=PulseCfg(
                ch=3, nqz=1, freq=580, gain=0.2, waveform=ConstWaveformCfg(length=0.064)
            ),
        ).acquire(env.soc, progress=False)
        assert baseline is not None and driven is not None
        # Density is supplied by the double; routing, not excitation, belongs here.
        groups = route_request(parse_six_fluxonium(document), request_of(env))
        assert {
            group.cavity
            for group in groups
            if any(
                event.gen_ch == 3
                for template in group.templates
                for event in template.events
            )
        } == {2}


@pytest.mark.parametrize("target", range(6))
def test_local_and_coil_currents_add_without_crosstalk_and_keep_native_snapshot(target):
    document = six_document()
    for qubit in document["qubits"].values():
        qubit["readout"]["resonator"]["charge_coefficient_ghz"] = 0.03
    try:
        settings = parse_six_fluxonium(document)
    except ValueError as error:
        pytest.fail(f"six-cavity material must accept local and coil DC lines: {error}")
    bias = settings.qubits.ordered()[target].dc_bias
    with environment(document) as env:
        local = env.create_device("FakeDevice", f"Q{target + 1}_bias")
        coil = env.create_device("FakeDevice", "coil_bias")
        initial = env.soc.binding.capture_snapshot()
        assert dict(initial.values) == {
            "coil_bias": 0.0,
            **{f"Q{i}_bias": 0.0 for i in range(1, 7)},
        }

        mux_program(env, order=tuple(range(6)), cavities=tuple(range(6))).acquire(
            env.soc, progress=False
        )
        request = request_of(env)
        samples = {window.channel: window.samples for window in request.readouts}

        def acquire(binding: SimulationBinding):
            # Keep the complete RNG identity fixed, including rounding noise.
            result = binding.execute(
                RoundRequest(request, binding.capture_snapshot(), 0)
            )
            if not isinstance(result, IntegratedRound):
                raise AssertionError(
                    "integrated request must return integrated statistics"
                )
            return np.asarray(
                [
                    channel.sums / (request.reps * samples[channel.channel])
                    for channel in result.statistics.channels
                ]
            )

        baseline = acquire(env.soc.binding)
        local.set_value(0.13 * bias.period)
        local_only = acquire(env.soc.binding)
        assert np.linalg.norm(local_only[target] - baseline[target]) > 1e-5
        others = [i for i in range(6) if i != target]
        np.testing.assert_allclose(local_only[others], baseline[others], atol=1e-10)

        local.set_value(0)
        coil.set_value(0.2)
        coil_only = acquire(env.soc.binding)
        for i in range(6):
            assert np.linalg.norm(coil_only[i] - baseline[i]) > 1e-5

        # The opposite local reduced flux cancels coil on this circuit only.
        compensation = -0.2 * bias.period / bias.coil_period
        local.set_value(compensation)
        combined = acquire(env.soc.binding)
        np.testing.assert_allclose(combined[target], baseline[target], atol=1e-10)
        np.testing.assert_allclose(combined[others], coil_only[others], atol=1e-10)
        assert dict(env.soc.binding.capture_snapshot().values) == {
            "coil_bias": 0.2,
            **{
                f"Q{i}_bias": compensation if i == target + 1 else 0.0
                for i in range(1, 7)
            },
        }
        assert all(value == 0.0 for _, value in initial.values)

    reference_document = six_document()
    # Local offset contributes 0.25+0.01*i and coil offset contributes 0.15.
    # Adding 0.13 local flux therefore gives 0.53..0.58 on the selected circuit.
    baseline_fluxes = (0.40, 0.41, 0.42, 0.43, 0.44, 0.45)
    shifted_fluxes = (0.53, 0.54, 0.55, 0.56, 0.57, 0.58)
    for i, qubit in enumerate(reference_document["qubits"].values()):
        qubit["readout"]["resonator"]["charge_coefficient_ghz"] = 0.03
        ref_bias = qubit["dc_bias"]
        ref_bias["offset"] = 0.0
        ref_bias["coil_offset"] = 0.0
        expected_flux = shifted_fluxes[i] if i == target else baseline_fluxes[i]
        ref_bias["source"]["initial"] = expected_flux * ref_bias["period"]
    with environment(reference_document) as reference:
        np.testing.assert_allclose(
            acquire(reference.soc.binding), local_only, atol=1e-10
        )


@pytest.mark.parametrize("output", ["integrated", "deferred_raw", "decimated"])
def test_different_sweep_sizes_do_not_reuse_cavity_noise(output):
    document = six_document()
    # Pulse ADC6 uses Q1's receiver, even when its frequency selects cavity 1.
    document["qubits"]["Q1"]["readout"]["adc"]["noise_psd_adc2_ns"] = 100.0
    with environment(document) as env:
        # Both acquires give cavity 1 a single-point partition starting at 0.
        # Extra points visit cavity 0, so only the total request size changes.
        long = pulse_program(env, [FREQUENCIES[1], *([FREQUENCIES[0]] * 12)], reps=32)
        short = pulse_program(env, [FREQUENCIES[1]], reps=32)
        if output == "decimated":
            first = long.acquire_decimated(env.soc, progress=False)
            second = short.acquire_decimated(env.soc, progress=False)
        else:
            first = long.acquire(env.soc, progress=False)
            second = short.acquire(env.soc, progress=False)

    # Raw materialization must keep its distinct identity after the next acquire
    # and backend close, not borrow a live RNG or the most recent request.
    if output == "deferred_raw":
        first, second = long.get_raw(), short.get_raw()
    assert first is not None and second is not None
    if output == "integrated":
        first_point = np.asarray(first[0]).reshape(13, -1, 2)[0]
        next_point = np.asarray(second[0]).reshape(1, -1, 2)[0]
    else:
        first_point = np.asarray(first[0]).reshape(32, 13, -1, 2)[:, 0]
        next_point = np.asarray(second[0]).reshape(32, 1, -1, 2)[:, 0]
    assert not np.array_equal(first_point, next_point), (
        "independent acquires must not reuse the same cavity receiver noise"
    )


def test_equidistant_readout_tone_fails_before_any_round_result():
    document = six_document()
    document["qubits"]["Q1"]["readout"]["resonator"]["frequency_ghz"] = 6.8
    document["qubits"]["Q2"]["readout"]["resonator"]["frequency_ghz"] = 7.024
    with environment(document) as env:
        program = pulse_program(env, [6912.0])
        with pytest.raises(ValueError, match="equidistant|tie|ambiguous"):
            program.acquire(env.soc, progress=False)
