"""Single-cavity acquisition at the public source and program boundaries.

Small retained spaces isolate composition. Production-sized cost is measured by
an author probe, not by weakening the environment defaults in these tests.
"""

import re
from dataclasses import replace
from warnings import catch_warnings, simplefilter

import numpy as np
import pytest
from zcu_tools.program.v2 import TimelineBuilder
from zcu_tools.program.v2.modules.pulse import PulseCfg
from zcu_tools.program.v2.modules.readout import PulseReadout, PulseReadoutCfg
from zcu_tools.program.v2.modules.waveform import ConstWaveformCfg
from zcu_tools.program.v2.simulation import IntegratedRound
from zcu_tools.simulate.adc import ProjectionChain
from zcu_tools.simulate.boundary import (
    ACQUISITION_RNG_VERSION,
    AcquireRequest,
    AcquisitionMode,
    ReadoutSlot,
    ReadoutWindow,
    RoundRequest,
    RoundSignals,
    TimelineTemplate,
)
from zcu_tools.simulate.evolution import EvolutionResult, PathDiagnostics
from zcu_tools.simulators.environment import SimulationEnvironment
from zcu_tools.simulators.single_fluxonium.config import parse_single_fluxonium
from zcu_tools.simulators.single_fluxonium.environment import readout as readout_owner
from zcu_tools.simulators.single_fluxonium.environment.runtime import (
    SingleFluxoniumRuntimeOptions,
    SingleFluxoniumSource,
)

from tests.core._simulation import TIME_BASE, tick_array, tick_tuple
from tests.program._profiles import profile_soccfg
from tests.program._timeline import compile_modules
from tests.simulators._engine import EngineDouble, controlled_engine
from tests.simulators._sources import single_environment as single_fluxonium
from tests.simulators.single_fluxonium.environment._inputs import settings, slot

pytestmark = pytest.mark.sim


def physical_settings():
    values = settings().model_dump(mode="json")
    values["chip"]["qubit"]["q_cap"] = 3000
    values["readout"]["resonator"]["charge_coefficient_ghz"] = 0.03
    values["readout"]["adc"]["gain"] = 1000
    values["numerics"]["time_scale"] = 0
    return parse_single_fluxonium(values)


def request_for(
    source, experiment="onetone", mode: AcquisitionMode = "integrated", reps=100_000
):
    facts = source.model_facts(source.snapshot())
    frequency = float(np.diff(facts.model.energies_ghz[:2])[0]) * 1000
    ends = (
        np.array([40.0, 60.0])
        if experiment in ("t1", "fastflux_t1")
        else np.full(2, 40.0)
    )
    pulses = []
    if experiment != "onetone":
        drive = slot(1, 0, 32, frequency_mhz=frequency, phase_deg=0.0, gain=1.0)
        if experiment == "rabi":
            drive.gain[:] = [0, 1]
        if experiment == "twotone":
            drive.frequency_mhz[:] = [frequency, frequency + 500]
        pulses.append(drive)
    if experiment == "fastflux_t1":
        pulses.append(slot(2, 32, 8, frequency_mhz=0.0, phase_deg=0.0, gain=0.1))
    readout = replace(
        slot(0, 40, 24, frequency_mhz=7000.0, phase_deg=0.0, gain=0.1),
        start_ticks=tick_array(ends / 1000),
    )
    pulses.append(readout)
    window = ReadoutSlot(
        0,
        8,
        TIME_BASE.period_ticks(1000),
        tick_array(ends[:, None] / 1000 + 0.002),
        np.full((2, 1), 7000.0),
        np.zeros((2, 1)),
        np.zeros((2, 1), dtype=np.int64),
    )
    compiled = TimelineTemplate(
        np.array([0, 1], dtype=np.int64),
        tuple(pulses),
        (window,),
        tick_array((ends + 24) / 1000),
    )
    return AcquireRequest(
        mode,
        (reps, 2),
        0,
        (ReadoutWindow(0, 0, 8, TIME_BASE.period_ticks(1000), tick_tuple((0.042,))),),
        123,
        0,
        ACQUISITION_RNG_VERSION,
        point_dims=(2,),
        point_names=("sweep",),
        reps=reps,
        templates=(compiled,),
        time_base=TIME_BASE,
    )


def expect_integrated(result):
    if not isinstance(result, IntegratedRound):
        raise AssertionError(
            "integrated source must deliver statistics and deferred raw"
        )
    return result


@pytest.mark.parametrize(
    "experiment", ["onetone", "twotone", "rabi", "t1", "fastflux_t1"]
)
def test_representative_single_points_deliver_given_populations_to_adc(experiment):
    config = physical_settings()
    env = single_fluxonium(config, soccfg=profile_soccfg("single_fluxonium"))
    # Deliberately return reverse point order with distinct supplied populations.
    expected = np.array([[0.8, 0.2, 0, 0], [0.3, 0.7, 0, 0]])
    engine = EngineDouble(
        result=EvolutionResult(
            np.array([1, 0], dtype=np.int64),
            np.array([np.diag(expected[1]), np.diag(expected[0])], dtype=np.complex128),
            PathDiagnostics(),
        )
    )
    source = SingleFluxoniumSource(
        config, env.devices, runtime=SingleFluxoniumRuntimeOptions(engine=engine)
    )
    try:
        request = request_for(source, experiment)
        result = expect_integrated(
            source.execute(RoundRequest(request, source.snapshot(), 0))
        )
        np.testing.assert_allclose(
            result.statistics.state_counts / request.reps, expected, atol=0.015, rtol=0
        )
        assert len(engine.calls) == 1
        assert result.statistics.channels[0].conditional_sums.shape == (2, 1, 4, 2)
        assert result.statistics.raw_identity.stream == (0, 0, 1)
    finally:
        source.close()
        env.close()


def _use_integrated(result: IntegratedRound | RoundSignals) -> None:
    expect_integrated(result)


def _use_deferred_raw(result: IntegratedRound | RoundSignals) -> None:
    expect_integrated(result).raw.materialize(1, 0)


def _use_decimated(result: IntegratedRound | RoundSignals) -> None:
    assert isinstance(result, RoundSignals)


@pytest.mark.parametrize(
    ("mode", "consume"),
    [
        pytest.param("integrated", _use_integrated, id="integrated"),
        pytest.param("integrated", _use_deferred_raw, id="deferred-raw"),
        pytest.param("decimated", _use_decimated, id="decimated"),
    ],
)
def test_residual_warning_names_acquire_point_once_across_templates(mode, consume):
    config = physical_settings()
    env = single_fluxonium(config, soccfg=profile_soccfg("single_fluxonium"))
    source = SingleFluxoniumSource(
        config,
        env.devices,
        runtime=SingleFluxoniumRuntimeOptions(engine=EngineDouble()),
    )
    try:
        request = request_for(source, mode=mode, reps=1)
        (base,) = request.templates
        (pulse,) = base.events
        (window,) = base.readouts
        herald = replace(pulse, start_ticks=tick_array([0.0, 0.0]), gain=np.ones(2))
        templates = []
        for points, starts in (([1, 3], [4.024, 0.031]), ([0, 2], [4.024, 4.024])):
            starts = np.array(starts)
            template = replace(
                base,
                points=np.array(points, dtype=np.int64),
                events=(herald, replace(pulse, start_ticks=tick_array(starts))),
                readouts=(
                    replace(
                        window,
                        trigger_ticks=tick_array(
                            np.column_stack((np.full(2, 0.002), starts + 0.002))
                        ),
                        frequency_mhz=np.tile(window.frequency_mhz, (1, 2)),
                        phase_deg=np.zeros((2, 2)),
                        generator_channels=np.zeros((2, 2), dtype=np.int64),
                    ),
                ),
                duration_ticks=tick_array(starts + 0.024),
            )
            templates.append(template)
        request = replace(
            request,
            loop_dims=(1, 4),
            point_dims=(4,),
            templates=tuple(templates),
            readouts=(
                replace(request.readouts[0], trigger_ticks=tick_tuple((0.002, 4.026))),
            ),
        )
        with catch_warnings(record=True) as seen:
            simplefilter("always")
            result = source.execute(RoundRequest(request, source.snapshot(), 0))
            residual = [
                str(w.message) for w in seen if "Residual photons" in str(w.message)
            ]
            consume(result)
            assert [
                str(w.message) for w in seen if "Residual photons" in str(w.message)
            ] == residual
        assert len(residual) == 1, residual
        assert re.findall(r"\bpoint (\d+)\b", residual[0]) == ["3"]
        assert "after event 0" in residual[0]
    finally:
        source.close()
        env.close()


def test_onetone_mean_matches_causal_scalar_cavity_solution():
    config = physical_settings()
    env = single_fluxonium(config, soccfg=profile_soccfg("single_fluxonium"))
    source = SingleFluxoniumSource(
        config,
        env.devices,
        runtime=SingleFluxoniumRuntimeOptions(engine=EngineDouble()),
    )
    try:
        request = request_for(source)
        try:
            result = expect_integrated(
                source.execute(RoundRequest(request, source.snapshot(), 0))
            )
        except NotImplementedError:
            pytest.fail("onetone acquire must compute physical cavity means")
        facts = source.model_facts(source.snapshot())
        frequency = facts.readout.frequencies_ghz[0, 0]
        external = 2 * np.pi * config.readout.resonator.kappa_external_mhz / 1000
        internal = 2 * np.pi * config.readout.resonator.kappa_internal_mhz / 1000
        pole = (external + internal) / 2 + 2j * np.pi * (frequency - 7)
        # The ADC samples at 2..9 ns after switch-on. The cavity starts in vacuum.
        emitted = 1 - external / (2 * pole) * (1 - np.exp(-pole * np.arange(2, 10)))
        mean = 1000 * np.conj(emitted).sum()
        expected = [mean.real, mean.imag]
        channel = result.statistics.channels[0]
        np.testing.assert_allclose(
            channel.conditional_sums[0, 0, 0], expected, atol=1e-6, rtol=1e-9
        )
        # Ground state is absorbing at zero temperature. Only ADC rounding noise
        # remains in the direct sum, with standard error sqrt(1/(12*reps)).
        np.testing.assert_allclose(
            channel.sums[0, 0] / request.reps, expected, atol=0.01, rtol=0
        )
    finally:
        source.close()
        env.close()


def test_delivered_raw_keeps_its_round_after_source_closes():
    config = physical_settings()
    env = single_fluxonium(config, soccfg=profile_soccfg("single_fluxonium"))
    source = SingleFluxoniumSource(
        config,
        env.devices,
        runtime=SingleFluxoniumRuntimeOptions(engine=EngineDouble()),
    )
    try:
        request = request_for(source, "rabi", reps=8)
        snapshot = source.snapshot()
        session = source.open_acquire(request)
        result = expect_integrated(session.sample_round(snapshot, 2))
        expected = result.raw.materialize(request.reps, request.avg_level)
        later = expect_integrated(session.sample_round(snapshot, 3))
        assert not np.array_equal(
            later.statistics.channels[0].sums, result.statistics.channels[0].sums
        )
    finally:
        source.close()
        env.close()
    for ch, raw in result.raw.materialize(request.reps, request.avg_level).items():
        np.testing.assert_array_equal(raw, expected[ch])


def named_drive_settings():
    values = physical_settings().model_dump(mode="json")
    values["flux_line"] = None
    values["drive_lines"] = {
        "first": {
            "name": "primary",
            "gen_ch": 1,
            "charge_drive_ghz_per_gain": {"real": 0.1, "imag": -0.02},
        },
        "second": {
            "name": "auxiliary",
            "gen_ch": 5,
            "charge_drive_ghz_per_gain": {"real": -0.05, "imag": 0.1},
        },
    }
    return parse_single_fluxonium(values)


def test_preflight_routes_overlapping_events_to_their_own_named_source():
    config = named_drive_settings()
    env = single_fluxonium(config, soccfg=profile_soccfg("single_fluxonium"))
    source = SingleFluxoniumSource(
        config,
        env.devices,
        runtime=SingleFluxoniumRuntimeOptions(engine=EngineDouble()),
    )
    try:
        request = request_for(source, "rabi")
        compiled = request.templates[0]
        second = slot(5, 8, 24, frequency_mhz=820, phase_deg=60, gain=-0.35)
        compiled = replace(compiled, events=(*compiled.events, second))
        request = replace(request, templates=(compiled,))
        validated = source.preflight(request, source.snapshot())
        tracks = validated.plans[0][0].batch.tracks
        assert [track.port for track in tracks] == ["primary", "auxiliary"]
        facts = source.model_facts(source.snapshot())
        model = facts.source.model((0,))
        charge = (
            model.eigenvectors.conj().T
            @ facts.model.charge_operator()
            @ model.eigenvectors
        )
        assert [drive.name for drive in model.drives] == ["primary", "auxiliary"]
        # Caller supplies distinct complex calibrations for the two named lines.
        for drive, calibration in zip(
            model.drives, (0.1 - 0.02j, -0.05 + 0.1j), strict=True
        ):
            np.testing.assert_allclose(
                drive.in_phase_ghz, calibration.real * charge, atol=1e-12
            )
            np.testing.assert_allclose(
                drive.quadrature_ghz, -calibration.imag * charge, atol=1e-12
            )
        np.testing.assert_array_equal(tracks[0].start_ns, [0, 0])
        np.testing.assert_array_equal(tracks[1].start_ns, [8, 8])
        np.testing.assert_array_equal(tracks[1].duration_ns, [24, 24])
        np.testing.assert_allclose(tracks[1].frequency_ghz, [0.82, 0.82])
        np.testing.assert_allclose(tracks[1].phase_rad, [np.pi / 3, np.pi / 3])
        np.testing.assert_allclose(tracks[1].amplitude, [-0.35, -0.35])
    finally:
        source.close()
        env.close()


@pytest.mark.parametrize("channel", [3, 6])
def test_preflight_rejects_unknown_generator_with_event_path(channel):
    config = named_drive_settings()
    env = single_fluxonium(config, soccfg=profile_soccfg("single_fluxonium"))
    source = SingleFluxoniumSource(
        config,
        env.devices,
        runtime=SingleFluxoniumRuntimeOptions(engine=EngineDouble()),
    )
    try:
        request = request_for(source, "rabi")
        compiled = request.templates[0]
        events = (replace(compiled.events[0], gen_ch=channel), *compiled.events[1:])
        request = replace(request, templates=(replace(compiled, events=events),))
        with pytest.raises(
            ValueError,
            match=rf"template.events.0.gen_ch.*unbound.*generator {channel}",
        ):
            source.preflight(request, source.snapshot())
    finally:
        source.close()
        env.close()


def test_program_acquire_raw_decimated_and_live_round_refresh():
    env = single_fluxonium(
        physical_settings(), soccfg=profile_soccfg("single_fluxonium")
    )
    try:
        readout = PulseReadoutCfg(
            gen_ch=0,
            ro_ch=0,
            nqz=1,
            freq=7000,
            gain=0.1,
            waveform=ConstWaveformCfg(length=0.024),
            ro_length=0.016,
            trig_offset=0.002,
        )
        pulse = PulseCfg(
            ch=1, nqz=1, freq=580, gain=0.2, waveform=ConstWaveformCfg(length=0.032)
        )
        program = compile_modules(
            env.soccfg,
            modules=[pulse.build("mw"), readout.build("ro")],
            reps=8,
        )
        bias = env.create_device("FakeDevice", physical_settings().dc_bias.source.name)

        def change_bias(*_args, **_kwargs):
            bias.set_value(0.2)

        try:
            average = program.acquire(
                env.soc,
                progress=False,
                round_hook=change_bias,
                rounds=2,
            )
        except NotImplementedError:
            pytest.fail("bound program acquire must return real single-cavity IQ")
        assert average is not None
        assert env.soc.binding.rounds[0].snapshot.values[0][1] == 0
        assert env.soc.binding.rounds[1].snapshot.values[0][1] == 0.2
        raw = program.get_raw()
        assert raw is not None and np.asarray(raw[0]).shape == (8, 1, 2)
        assert np.linalg.norm(average[0]) > 1
        traces = program.acquire_decimated(
            env.soc,
            progress=False,
            rounds=2,
        )
        assert traces is not None
        raw = program.get_raw()
        assert raw is not None
        trace = np.asarray(traces[0])
        np.testing.assert_allclose(
            np.asarray(raw[0]).reshape(-1, 2),
            trace.reshape(-1, trace.shape[-2], 2).sum(axis=1),
            atol=(trace.shape[-2] + 1) / 2,
            rtol=0,
        )
    finally:
        env.close()


def _photon_limit_config(*, coupling_ghz: float, linewidth_mhz: float = 1):
    settings = physical_settings().model_dump(mode="json")
    settings["readout"]["resonator"].update(
        charge_coefficient_ghz=coupling_ghz, kappa_external_mhz=linewidth_mhz
    )
    return parse_single_fluxonium(settings)


def _photon_limit_engine(probabilities):
    return EngineDouble(
        result=EvolutionResult(
            np.arange(len(probabilities), dtype=np.int64),
            np.array([np.diag(row) for row in probabilities], dtype=np.complex128),
            PathDiagnostics(),
        )
    )


def _acquire_photon_limit_messages(
    env: SimulationEnvironment, *, freq_mhz: float, gain: float
) -> list[str]:
    builder = TimelineBuilder(env.soccfg, reps=8)
    sweep = builder.add_table_sweep("gain", [gain, gain / 2])
    readout = PulseReadoutCfg(
        gen_ch=0,
        ro_ch=0,
        nqz=1,
        freq=freq_mhz,
        gain=gain,
        waveform=ConstWaveformCfg(length=0.024),
        ro_length=0.016,
    )
    builder.emit(PulseReadout("ro", readout, gain=sweep))
    builder.delay_by_timeline()
    with catch_warnings(record=True) as caught:
        simplefilter("always")
        average = builder.build().acquire(env.soc, progress=False, rounds=2)
    assert average is not None
    return [
        str(item.message)
        for item in caught
        if item.category is UserWarning and "n_max=" in str(item.message)
    ]


@pytest.mark.parametrize("preset", ["single_fluxonium", "integer_fluxonium"])
def test_acquire_with_two_retained_levels(preset):
    document = physical_settings().model_dump(mode="json")
    document["numerics"]["truncation"]["levels"] = 2
    env = single_fluxonium(
        parse_single_fluxonium(document),
        soccfg=profile_soccfg("single_fluxonium"),
        readout_preset=preset,
    )
    try:
        assert _acquire_photon_limit_messages(env, freq_mhz=7000, gain=0.0) == []
    finally:
        env.close()


@pytest.mark.parametrize("preset", ["single_fluxonium", "integer_fluxonium"])
@pytest.mark.parametrize(
    "coupling_ghz, gain, expected",
    [(0.03, 0.1, True), (1e-6, 0.1, False), (0.03, 0.0, False)],
)
def test_compiled_acquire_warns_once_for_the_cavity_limit(
    coupling_ghz, gain, expected, preset, monkeypatch
):
    # The production calibration is an environment constant, not a YAML option.
    constant = (
        "SINGLE_READOUT_LIMIT_FRACTIONS"
        if preset == "single_fluxonium"
        else "INTEGER_READOUT_LIMIT_FRACTIONS"
    )
    monkeypatch.setattr(readout_owner, constant, (1e-6, 1e-6))
    config = _photon_limit_config(coupling_ghz=coupling_ghz)
    engine = _photon_limit_engine([[0.5, 0.5, 0, 0], [0.3, 0.7, 0, 0]])
    env = single_fluxonium(
        config,
        soccfg=profile_soccfg("single_fluxonium"),
        engine=engine,
        readout_preset=preset,
    )
    try:
        limits = _acquire_photon_limit_messages(env, freq_mhz=7000, gain=gain)
        calls = len(engine.calls)
        assert _acquire_photon_limit_messages(env, freq_mhz=7000, gain=gain) == limits
        assert len(engine.calls) == calls
    finally:
        env.close()
    assert len(limits) == int(expected)
    if expected:
        message = limits[0]
        assert f"{preset} R1" in message
        assert "occupied levels 0 (50%), 1 (70%);" in message
        for field in ("n_bar=", "n_max=", "nearest level ", "gain scale<="):
            assert field in message


@pytest.mark.parametrize(
    ("preset", "driven_level"),
    [("single_fluxonium", 0), ("single_fluxonium", 1), ("integer_fluxonium", 1)],
)
@pytest.mark.parametrize("driven_population", [0.009, 0.011])
def test_only_an_occupied_over_limit_level_warns(
    preset, driven_level, driven_population, monkeypatch
):
    # The narrow tone exceeds the driven level's limit and leaves the other
    # level in range. Level 0 has the lower limit in this configuration.
    # Use both sides of 1% here: converting densities to populations can round
    # the boundary down. The diagnostic seam tests an exact 1% population.
    # Public circuit settings cannot set c; use synthetic fractions for the single case.
    if preset == "single_fluxonium":
        monkeypatch.setattr(readout_owner, "SINGLE_READOUT_LIMIT_FRACTIONS", (1.0, 1.0))
    config = _photon_limit_config(coupling_ghz=0.03, linewidth_mhz=0.0001)
    populations = [0.0, 0.0, 0.0, 0.0]
    populations[driven_level] = driven_population
    populations[1 - driven_level] = 1 - driven_population
    engine = _photon_limit_engine([populations] * 2)
    env = single_fluxonium(
        config,
        soccfg=profile_soccfg("single_fluxonium"),
        engine=engine,
        readout_preset=preset,
    )
    source = SingleFluxoniumSource(config, env.devices)
    try:
        facts = source.model_facts(source.snapshot())
        frequency_mhz = float(facts.readout.frequencies_ghz[driven_level, 0] * 1000)
        limits = _acquire_photon_limit_messages(env, freq_mhz=frequency_mhz, gain=0.1)
    finally:
        try:
            source.close()
        finally:
            env.close()
    if driven_population < 0.01:
        assert not limits
    else:
        assert len(limits) == 1
        assert f"{preset} R1" in limits[0]
        assert f"level {driven_level}" in limits[0]
        assert f"{driven_level} (1.1%)" in limits[0]
        assert f"{1 - driven_level} (98.9%)" in limits[0]


def test_acquire_does_not_mix_photons_and_limits_from_different_levels(monkeypatch):
    monkeypatch.setattr(readout_owner, "SINGLE_READOUT_LIMIT_FRACTIONS", (1.0, 1.0))
    config = _photon_limit_config(coupling_ghz=0.03, linewidth_mhz=0.0001)

    def acquire(ground_population: float) -> list[str]:
        engine = _photon_limit_engine(
            [[ground_population, 1 - ground_population, 0, 0]] * 2
        )
        env = single_fluxonium(
            config, soccfg=profile_soccfg("single_fluxonium"), engine=engine
        )
        source = SingleFluxoniumSource(config, env.devices)
        try:
            facts = source.model_facts(source.snapshot())
            frequency_mhz = float(facts.readout.frequencies_ghz[1, 0] * 1000)
            return _acquire_photon_limit_messages(
                env, freq_mhz=frequency_mhz, gain=0.0035
            )
        finally:
            try:
                source.close()
            finally:
                env.close()

    # Level 1 is resonant. Its photons exceed level 0's limit, but both
    # levels stay below their own limits, even with level 0 occupied.
    assert acquire(0.0) == []
    assert acquire(0.011) == []


def test_changed_settings_refresh_snapshot_identity_and_physical_facts():
    config = physical_settings()
    env = single_fluxonium(config, soccfg=profile_soccfg("single_fluxonium"))
    source = SingleFluxoniumSource(
        config,
        env.devices,
        runtime=SingleFluxoniumRuntimeOptions(engine=EngineDouble()),
    )
    try:
        request = request_for(source, reps=8)
        before = source.snapshot()
        old_facts = source.model_facts(before)
        source.settings = config.model_copy(
            update={
                "readout": config.readout.model_copy(
                    update={
                        "adc": config.readout.adc.model_copy(update={"gain": 2000.0})
                    }
                )
            }
        )
        after = source.snapshot()
        assert after.model_identity != before.model_identity
        assert after.values == before.values
        assert source.model_facts(after) is not old_facts
        result = expect_integrated(source.execute(RoundRequest(request, after, 0)))
    finally:
        source.close()
        env.close()
    assert result.statistics.channels[0].sums.shape == (2, 1, 2)


def test_builder_backend_cleanup_rejects_later_work_but_leaves_drivers_owned():
    env = single_fluxonium(
        physical_settings(), soccfg=profile_soccfg("single_fluxonium")
    )
    driver = env.create_device("FakeDevice", physical_settings().dc_bias.source.name)
    try:
        env.close()
        with pytest.raises(RuntimeError, match="closed"):
            env.soc.binding.capture_snapshot()
        assert driver.get_value() == 0
        driver.set_value(0.2)
        assert driver.get_value() == 0.2
    finally:
        env.devices.close_all_devices()


def test_dc_only_single_source_acquires_without_a_fast_flux_route():
    values = physical_settings().model_dump(mode="json")
    values["flux_line"] = None
    try:
        config = parse_single_fluxonium(values)
    except ValueError as error:
        pytest.fail(
            f"DC-only material must admit an explicitly unbound flux line: {error}"
        )
    env = single_fluxonium(config, soccfg=profile_soccfg("single_fluxonium"))
    try:
        readout = PulseReadoutCfg(
            gen_ch=0,
            ro_ch=0,
            nqz=1,
            freq=7000,
            gain=0.1,
            waveform=ConstWaveformCfg(length=0.024),
            ro_length=0.016,
        )
        program = compile_modules(
            env.soccfg,
            modules=[readout.build("ro")],
            reps=8,
        )
        average = program.acquire(env.soc, progress=False)
        assert average is not None and np.linalg.norm(average[0]) > 1
        assert program.get_raw() is not None
    finally:
        env.close()


def cavity_request(source, placement):
    request = request_for(source, reps=1)
    original = request.templates[0]
    probe = slot(0, 0, 240, frequency_mhz=7000.0, gain=0.15)
    probe.gain[0] = 0
    terminal = slot(0, 400, 240, frequency_mhz=7000.0, gain=0.0)
    events = (probe,) if placement == "terminal" else (probe, terminal)
    if placement == "between":
        first = slot(0, 0, 40, frequency_mhz=7000.0, gain=0.0)
        events = (first, slot(0, 100, 100, frequency_mhz=7000.0, gain=0.15), terminal)
    triggers = {
        "terminal": (0.2,),
        "untriggered": (0.6,),
        "between": (0.002, 0.402),
        "herald": (0.2, 0.6),
    }[placement]
    shape = (2, len(triggers))
    window = replace(
        original.readouts[0],
        trigger_ticks=tick_array(np.tile(triggers, (2, 1))),
        frequency_mhz=np.full(shape, 7000.0),
        phase_deg=np.zeros(shape),
        generator_channels=np.zeros(shape, dtype=np.int64),
    )
    timeline = replace(
        original,
        events=events,
        readouts=(window,),
        duration_ticks=tick_array([0.64, 0.64]),
    )
    return replace(
        request,
        templates=(timeline,),
        readouts=(replace(request.readouts[0], trigger_ticks=tick_tuple(triggers)),),
    )


def test_disconnected_probe_keeps_the_entire_dc_wait():
    config = settings()
    env = single_fluxonium(config, soccfg=profile_soccfg("single_fluxonium"))
    source = SingleFluxoniumSource(
        config,
        env.devices,
        runtime=SingleFluxoniumRuntimeOptions(engine=EngineDouble()),
    )
    try:
        prepared = source.prepare(cavity_request(source, "between"), source.snapshot())
        chain = prepared.raw.readout
        assert isinstance(chain, ProjectionChain)
        np.testing.assert_allclose(chain.free_ns[0], 400.0)
    finally:
        source.close()
        env.close()


@pytest.mark.parametrize("placement", ["terminal", "untriggered", "herald"])
def test_cavity_power_transfers_population_without_creating_reads(placement):
    config = physical_settings()
    env = single_fluxonium(config, soccfg=profile_soccfg("single_fluxonium"))
    source = SingleFluxoniumSource(
        config,
        env.devices,
        runtime=SingleFluxoniumRuntimeOptions(engine=EngineDouble()),
    )
    try:
        request = cavity_request(source, placement)
        triggers = request.readouts[0].trigger_ticks
        snapshot = source.snapshot()
        prepared = source.prepare(request, snapshot)
        chain = prepared.raw.readout
        if isinstance(chain, ProjectionChain):
            assert len(chain.transitions) == len(triggers) - 1
        else:
            assert len(chain.populations) == len(triggers) == 1
        assert prepared.populations[0, 0] == pytest.approx(1.0)
        assert prepared.populations[1, 0] < prepared.populations[0, 0] - 1e-10
        if placement == "herald":
            assert isinstance(chain, ProjectionChain)
            assert chain.initial[1, 0] < chain.initial[0, 0] - 1e-10
            assert chain.transitions[0][1, 0, 0] < chain.transitions[0][0, 0, 0] - 1e-10
        trace = source.prepare(replace(request, mode="decimated"), snapshot)
        np.testing.assert_allclose(trace.populations, prepared.populations)
    finally:
        source.close()
        env.close()


def test_photon_warning_uses_occupation_before_the_readout_kick():
    values = physical_settings().model_dump(mode="json")
    values["chip"]["qubit"].update(
        ej_ghz=5.0, ec_ghz=1.1, el_ghz=0.6, q_cap=1e6, q_ind=1e8, xqp=2e-7
    )
    values["chip"]["temperature_k"] = 0.05
    values["dc_bias"]["offset_phi0"] = 0.55
    values["numerics"]["truncation"].update(native_cutoff=40, levels=21)
    values["readout"]["resonator"].update(frequency_ghz=7.2, kappa_internal_mhz=0.1)
    config = parse_single_fluxonium(values)
    env = single_fluxonium(config, soccfg=profile_soccfg("single_fluxonium"))
    engine = _photon_limit_engine(np.eye(21)[[0, 0]])
    source = SingleFluxoniumSource(
        config, env.devices, runtime=SingleFluxoniumRuntimeOptions(engine=engine)
    )
    try:
        request = request_for(source, reps=1)
        template = request.templates[0]
        probe = slot(0, 0, 1250, frequency_mhz=7200.0, gain=0.10)
        window = replace(
            template.readouts[0],
            samples=1251,
            trigger_ticks=tick_array(np.zeros((2, 1))),
            frequency_mhz=np.full((2, 1), 7200.0),
        )
        timeline = replace(
            template,
            events=(probe,),
            readouts=(window,),
            duration_ticks=tick_array([1.251, 1.251]),
        )
        request = replace(
            request,
            templates=(timeline,),
            readouts=(
                replace(
                    request.readouts[0], samples=1251, trigger_ticks=tick_tuple((0.0,))
                ),
            ),
        )
        for _ in range(2):
            source.begin_acquire()
            prepared = source.prepare(request, source.snapshot())
            # Analytic ring-up and refined 1.25 ns quadrature through the 0→9 resonance.
            assert prepared.populations[0, 9] == pytest.approx(0.15070, abs=0.01)
            with pytest.warns(UserWarning, match=r"occupied levels 0 \(100%\);"):
                source.warn_photon_limits()
    finally:
        source.close()
        env.close()


@pytest.mark.parametrize("placement", ["untriggered", "between"])
def test_cavity_transfer_reaches_the_next_control_span(placement):
    config = physical_settings()
    env = single_fluxonium(config, soccfg=profile_soccfg("single_fluxonium"))
    engine = EngineDouble()
    source = SingleFluxoniumSource(
        config, env.devices, runtime=SingleFluxoniumRuntimeOptions(engine=engine)
    )
    try:
        request = cavity_request(source, placement)
        template = request.templates[0]
        drive = slot(1, 300, 32, frequency_mhz=500.0, gain=0.1)
        controlled = replace(
            template, events=(*template.events[:-1], drive, template.events[-1])
        )
        source.prepare(replace(request, templates=(controlled,)), source.snapshot())
        # The prescribed identity evolution must still pass the earlier
        # photon transfer to the engine at the microwave onset.
        inputs = [
            batch.initial_densities[i]
            for _, batches in engine.calls
            for batch in batches
            if batch.start_ns is not None and batch.initial_densities is not None
            for i, start in enumerate(batch.start_ns)
            if start == 300.0 and batch.points[i] == 1
        ]
        assert any(0.5 < density[0, 0].real < 1.0 - 1e-10 for density in inputs)
    finally:
        source.close()
        env.close()


def test_preflight_uses_calibrated_delay_to_pair_a_trigger_after_terminal_start():
    config = settings()
    env = single_fluxonium(config, soccfg=profile_soccfg("single_fluxonium"))
    source = SingleFluxoniumSource(config, env.devices)
    try:
        window = ReadoutSlot(
            0,
            4,
            TIME_BASE.period_ticks(1000),
            tick_array([[0.025, 0.031], [0.025, 0.031]]),
            np.full((2, 2), 7000.0),
            np.zeros((2, 2)),
            np.zeros((2, 2), dtype=np.int64),
        )
        compiled = TimelineTemplate(
            np.arange(2, dtype=np.int64),
            (
                slot(0, 16, 4, frequency_mhz=7000.0),
                slot(0, 24, 4, frequency_mhz=7000.0),
            ),
            (window,),
            tick_array([0.040, 0.040]),
        )
        request = AcquireRequest(
            "integrated",
            (1, 2),
            0,
            (
                ReadoutWindow(
                    0, 0, 4, window.sample_period_ticks, tick_tuple((0.025, 0.031))
                ),
            ),
            123,
            0,
            "test",
            point_dims=(2,),
            point_names=("sweep",),
            templates=(compiled,),
            time_base=TIME_BASE,
        )
        receiver = config.readout.adc.model_copy(update={"time_of_flight_ns": 5.0})
        ((plan,),) = source.preflight(
            request, source.snapshot(), receivers=(receiver,)
        ).plans
        # The first ADC grid reads [20,23] ns in device time, before terminal.
        for (projection,) in plan.projective_reads:
            assert projection.start_ns == 16
            (trigger,) = projection.triggers
            assert (trigger.read_index, trigger.trigger_ns) == (0, 25)
        herald, terminal = plan.read_events
        assert herald.read_indices == ((0,), (0,))
        assert terminal.read_indices == ((1,), (1,))
    finally:
        source.close()
        env.close()


def test_source_rejects_invalidated_session_and_refreshes_mutated_controls():
    env = single_fluxonium(
        physical_settings(), soccfg=profile_soccfg("single_fluxonium")
    )
    source = SingleFluxoniumSource(
        physical_settings(),
        env.devices,
        runtime=SingleFluxoniumRuntimeOptions(engine=EngineDouble()),
    )
    try:
        request = request_for(source, "rabi", reps=100_000)
        try:
            session = source.open_acquire(request)
        except NotImplementedError:
            pytest.fail("open_acquire must return a live single-cavity session")
        first = expect_integrated(session.sample_round(source.snapshot(), 0))
        request.templates[0].events[0].gain[:] = 0
        second = expect_integrated(session.sample_round(source.snapshot(), 0))
        calls = controlled_engine(source.engine).calls
        assert len(calls) == 2
        (_, first_batches), (_, second_batches) = calls
        (first_batch,), (second_batch,) = first_batches, second_batches
        assert len(first_batch.tracks) == len(second_batch.tracks) == 1
        first_track, second_track = first_batch.tracks[0], second_batch.tracks[0]
        assert np.any(first_track.amplitude != 0)
        np.testing.assert_array_equal(second_track.amplitude, 0)
        np.testing.assert_array_equal(second_batch.points, first_batch.points)
        np.testing.assert_array_equal(second_track.start_ns, first_track.start_ns)
        np.testing.assert_array_equal(second_track.duration_ns, first_track.duration_ns)
        assert (
            first.statistics.channels[0].sums.shape
            == second.statistics.channels[0].sums.shape
        )
        source.open_acquire(request)
        with pytest.raises(RuntimeError, match="active"):
            session.sample_round(source.snapshot(), 1)
        source.close()
        with pytest.raises(RuntimeError, match="closed|active"):
            source.execute(RoundRequest(request, env.soc.binding.capture_snapshot(), 0))
    finally:
        source.close()
        env.close()
