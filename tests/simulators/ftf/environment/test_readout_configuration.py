"""Detached readout values and the public settings-to-author adapter contract."""

from contextlib import ExitStack
from dataclasses import replace

import pytest
from zcu_tools.resources.simulation_schema import ReceiverBackground
from zcu_tools.simulate.adc import (
    BackgroundBandEdge,
    BackgroundBandEdges,
    BackgroundRipple,
    BackgroundRoughness,
)
from zcu_tools.simulators.ftf import environment as ftf_module
from zcu_tools.simulators.ftf.config import parse_ftf
from zcu_tools.simulators.ftf.environment import ftf
from zcu_tools.simulators.ftf.environment.preparation import preparation_key
from zcu_tools.simulators.ftf.environment.readout import readout_configuration

from tests.program._profiles import load_mux_soccfg, load_soccfg
from tests.simulators._sources import own_environment
from tests.simulators.ftf.config._data import dual_readout_document, ftf_document
from tests.simulators.ftf.environment._templates import request


@pytest.mark.parametrize(
    ("pulse_route", "mux_gen", "mux_adcs", "expected"),
    [
        pytest.param((0, 0), 7, (2, 3), ((0, 0), (7, 2), (7, 3)), id="default-wiring"),
        pytest.param((4, 3), 1, (4, 1), ((1, 1), (1, 4), (4, 3)), id="rewired"),
        pytest.param((1, 2), None, (), ((1, 2),), id="pulse-only"),
    ],
)
def test_environment_declares_only_configured_adc_routes(
    pulse_route: tuple[int, int],
    mux_gen: int | None,
    mux_adcs: tuple[int, ...],
    expected: tuple[tuple[int, int], ...],
) -> None:
    document = ftf_document() if mux_gen is None else dual_readout_document(mux_adcs)
    drive_lines = document["drive_lines"]
    assert isinstance(drive_lines, dict)
    drive_lines["mw2"] = {**drive_lines["mw"], "gen_ch": 3}
    readout = document["readout"]
    assert isinstance(readout, dict)
    readout["drive"]["gen_ch"], readout["adc"]["ro_ch"] = pulse_route
    if mux_gen is None:
        board = load_soccfg(8, 5)
    else:
        readout["mux"]["gen_ch"] = mux_gen
        board = load_mux_soccfg(8, 5, gen_ch=mux_gen, ro_chs=mux_adcs)

    with ExitStack() as cleanup:
        env = own_environment(cleanup, ftf(parse_ftf(document), soccfg=board))
        assert env.soccfg.get_cfg() == board.get_cfg() == env.soc.get_cfg()
        assert tuple(sorted(env.soc.routes)) == expected


def test_environment_rejects_a_drive_generator_missing_from_the_board() -> None:
    settings = parse_ftf(ftf_document())
    # Readout fits; the configured charge drive on DAC 2 does not.
    board = load_soccfg(2, 1)

    with (
        ExitStack() as cleanup,
        pytest.raises(ValueError, match=r"invalid simulation .*\b2\b"),
    ):
        own_environment(cleanup, ftf(settings, soccfg=board))


def test_readout_configuration_preserves_pulse_without_mux() -> None:
    config = readout_configuration(parse_ftf(ftf_document()))
    expected = ftf_module.FTFReceiverConfig(
        ro_ch=0,
        gain=10000.0,
        noise_psd_adc2_ns=0.0,
        ripple_period_mhz=1000.0,
        pivot_ghz=0.0,
    )
    assert getattr(config, "pulse", None) == expected
    assert getattr(config, "mux", "missing") is None


def test_readout_configuration_preserves_both_paths_and_all_calibrations() -> None:
    try:
        settings = parse_ftf(dual_readout_document())
    except ValueError as error:
        pytest.fail(f"dual-readout settings must adapt to detached values: {error}")
    config = readout_configuration(settings)
    assert config.pulse.ro_ch == 0
    mux = config.mux
    assert mux is not None
    assert mux.gen_ch == 1
    assert mux.input_per_gain == -2.0
    assert mux.receivers == (
        ftf_module.FTFReceiverConfig(
            ro_ch=4,
            gain=1000.0,
            phase_deg=10.0,
            offset_adc=(0.1, -0.2),
            noise_psd_adc2_ns=1.0,
            time_of_flight_ns=20.0,
            ripple_period_mhz=1000.0,
            pivot_ghz=0.0,
        ),
        ftf_module.FTFReceiverConfig(
            ro_ch=1,
            gain=1001.0,
            phase_deg=11.0,
            offset_adc=(1.1, -0.2),
            noise_psd_adc2_ns=2.0,
            time_of_flight_ns=21.0,
            ripple_period_mhz=1000.0,
            pivot_ghz=0.0,
        ),
    )
    assert config.pulse == readout_configuration(parse_ftf(ftf_document())).pulse


def test_readout_configuration_preserves_optional_background_for_both_paths() -> None:
    document = dual_readout_document()
    background = ReceiverBackground.model_validate(
        {
            "ripple_period_mhz": 1000.0,
            "pivot_ghz": 0.0,
            "extra_ripples": [{"depth": 0.04, "period_mhz": 44.0}],
            "roughness": {"amplitude": 0.02, "correlation_mhz": 50.0, "seed": 82},
            "band_edges": {"low": {"corner_ghz": 3.7, "rolloff_db_per_ghz": 30.0}},
        }
    )
    readout = document["readout"]
    assert isinstance(readout, dict)
    readout["adc"]["background"] = background.model_dump()
    for receiver in readout["mux"]["adc"]:
        receiver["background"] = background.model_dump()
    config = readout_configuration(parse_ftf(document))
    assert config.mux is not None
    for receiver in (config.pulse, *config.mux.receivers):
        assert receiver.extra_ripples == (BackgroundRipple(0.04, 44.0),)
        assert receiver.roughness == BackgroundRoughness(0.02, 50.0, 82)
        assert receiver.band_edges == BackgroundBandEdges(
            low=BackgroundBandEdge(3.7, 30.0)
        )
    key = preparation_key(request(), config)
    assert key == preparation_key(request(), readout_configuration(parse_ftf(document)))
    assert key != preparation_key(
        request(), readout_configuration(parse_ftf(ftf_document()))
    )


def test_readout_configuration_preserves_background_for_pulse_and_mux() -> None:
    document = dual_readout_document()
    background = {
        "ripple_depth": 0.1,
        "ripple_period_mhz": 30.0,
        "ripple_phase_deg": 45.0,
        "slope_db_per_ghz": -3.0,
        "pivot_ghz": 7.0,
    }
    readout = document["readout"]
    assert isinstance(readout, dict)
    readout["adc"]["background"] = background
    for receiver in readout["mux"]["adc"]:
        receiver["background"] = background
    settings = parse_ftf(document)
    config = readout_configuration(settings)
    assert config.mux is not None
    for receiver in (config.pulse, *config.mux.receivers):
        for field, expected in background.items():
            assert getattr(receiver, field) == expected


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ripple_depth", 0.2),
        ("ripple_period_mhz", 30.0),
        ("ripple_phase_deg", 45.0),
        ("slope_db_per_ghz", -3.0),
        ("pivot_ghz", 7.0),
    ],
)
def test_preparation_key_accepts_receiver_background_and_distinguishes_changes(
    field, value
):
    config = readout_configuration(parse_ftf(ftf_document()))
    acquire = request()
    before = preparation_key(acquire, config)
    changed = replace(config, pulse=replace(config.pulse, **{field: value}))
    assert preparation_key(acquire, changed) != before
    assert preparation_key(acquire, config) == before


def mux_configuration(channels: tuple[int, ...] = (4, 1)):
    config_type = getattr(ftf_module, "FTFMuxReadoutConfig", None)
    assert config_type is not None, "FTF must expose the detached mux capability"
    return config_type(
        gen_ch=100,
        input_per_gain=-2.0,
        receivers=tuple(
            ftf_module.FTFReceiverConfig(
                ro_ch=ch,
                gain=1.0,
                noise_psd_adc2_ns=0.0,
                ripple_period_mhz=1000.0,
                pivot_ghz=0.0,
            )
            for ch in channels
        ),
    )


@pytest.mark.parametrize("channels", [(1,), tuple(range(1, 9)), (100, 200)])
def test_detached_mux_accepts_one_to_eight_receivers_and_high_indices(
    channels: tuple[int, ...],
) -> None:
    mux = mux_configuration(channels)
    assert tuple(r.ro_ch for r in mux.receivers) == channels
    assert mux.gen_ch == 100
    assert mux.input_per_gain == -2.0


@pytest.mark.parametrize("channels", [(), tuple(range(1, 10)), (1, 1)])
def test_detached_mux_rejects_invalid_receiver_count_or_duplicates(
    channels: tuple[int, ...],
) -> None:
    valid = mux_configuration()
    assert len(valid.receivers) == 2
    with pytest.raises(ValueError, match="receiver"):
        mux_configuration(channels)


@pytest.mark.parametrize("gen_ch", [-1, 1.5, True])
def test_detached_mux_rejects_invalid_generator(gen_ch: object) -> None:
    mux = mux_configuration()
    with pytest.raises(ValueError, match="gen_ch"):
        replace(mux, gen_ch=gen_ch)


@pytest.mark.parametrize("input_per_gain", [float("nan"), float("inf")])
def test_detached_mux_rejects_nonfinite_calibration(input_per_gain: float) -> None:
    mux = mux_configuration()
    with pytest.raises(ValueError, match="input_per_gain"):
        replace(mux, input_per_gain=input_per_gain)


def test_detached_readout_rejects_receiver_shared_by_pulse_and_mux() -> None:
    mux = mux_configuration()
    pulse = ftf_module.FTFReceiverConfig(
        ro_ch=4,
        gain=1.0,
        noise_psd_adc2_ns=0.0,
        ripple_period_mhz=1000.0,
        pivot_ghz=0.0,
    )
    with pytest.raises(ValueError, match="duplicate.*receiver|receiver.*duplicate"):
        ftf_module.FTFReadoutConfig(pulse=pulse, mux=mux)
