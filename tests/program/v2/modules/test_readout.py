from pathlib import Path

import numpy as np
import pytest
from pydantic import BaseModel, ValidationError
from zcu_tools import cfg_model as core
from zcu_tools.program.v2 import TimelineProgramV2
from zcu_tools.program.v2.modules import ModuleCfgFactory
from zcu_tools.program.v2.modules.readout import (
    AbsReadoutCfg,
    PulseReadout,
    PulseReadoutCfg,
    Readout,
)
from zcu_tools.program.v2.modules.waveform import (
    ArbWaveformCfg,
    ConstWaveformCfg,
    FlatTopWaveformCfg,
)
from zcu_tools.resources.waveform_assets import ArbWaveformDatabase

from tests.program._profiles import RO_MHZ, load_soccfg
from tests.program._timeline import compile_modules

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_pulse_ro_cfg(ch=3, ro_ch=None):
    return PulseReadoutCfg.model_validate(
        {
            "gen_ch": ch,
            "nqz": 1,
            "freq": 700.0,
            "gain": 0.8,
            "waveform": ConstWaveformCfg(length=0.5),
            "ro_ch": ro_ch if ro_ch is not None else ch,
            "ro_length": 1.0,
        }
    )


def test_readout_cfg_namespace_dispatches_nested_pulse():
    class Modules(BaseModel):
        readout: Readout.Cfg
        pulse: PulseReadout.Cfg

    cfg = _make_pulse_ro_cfg()
    modules = Modules.model_validate({"readout": cfg.to_dict(), "pulse": cfg.to_dict()})
    assert modules.readout == cfg
    assert modules.pulse == cfg
    assert isinstance(Readout("readout", modules.readout), PulseReadout)


@pytest.mark.parametrize("gain", [1.2, -1.2])
def test_readout_scalar_gain_outside_full_scale_fails_at_construction(
    gain: float,
) -> None:
    with pytest.raises(ValidationError) as error:
        PulseReadoutCfg(
            gen_ch=0,
            nqz=1,
            freq=100.0,
            gain=gain,
            waveform=ConstWaveformCfg(length=0.1),
            ro_ch=0,
            ro_length=0.1,
        )

    assert {item["loc"][0] for item in error.value.errors()} == {"gain"}


@pytest.mark.parametrize(
    "length,ro_length,expected_us",
    [(0.5, 2.0, 1.0), (3.0, 0.5, 3.5), (0.0, 0.0, 0.5)],
)
def test_nominal_duration_covers_only_generator_and_delays_without_clock_rounding(
    length: float, ro_length: float, expected_us: float
) -> None:
    cfg = _make_pulse_ro_cfg(ch=2, ro_ch=1)
    cfg.set_param("length", length)
    cfg.ro_length = ro_length
    cfg.pre_delay = 0.25
    cfg.post_delay = 0.25
    cfg.trig_offset = 0.4

    assert cfg.nominal_duration_us() == pytest.approx(expected_us)


class TestReadoutFactory:
    def test_dispatch_pulse(self):
        ro = Readout("ro", _make_pulse_ro_cfg())
        assert isinstance(ro, PulseReadout)

    def test_unknown_cfg_raises(self):
        class UnknownCfg(AbsReadoutCfg):
            type: str = "unknown"

            def build(self, name):
                raise NotImplementedError

            def set_param(self, name, value):
                raise NotImplementedError

        with pytest.raises(NotImplementedError):
            Readout("ro", UnknownCfg())

    def test_name_set(self):
        ro = Readout("myro", _make_pulse_ro_cfg())
        assert ro.name == "myro"


@pytest.mark.parametrize("flat_top", [False, True])
def test_native_readout_conversion_binds_arb_to_explicit_capture(tmp_path, flat_top):
    first = tmp_path / "first"
    first.mkdir()
    np.savez(first / "shape.npz", time=[0.0, 0.5], idata=[0.0, 1.0], qdata=[0.0, 0.0])
    context = core.CfgValidationContext(assets=ArbWaveformDatabase.info_at(first))
    raw = {
        "type": "readout/pulse",
        "gen_ch": 1,
        "nqz": 1,
        "freq": 700.0,
        "gain": 0.4,
        "waveform": {
            "style": "flat_top",
            "length": 2.0,
            "raise_waveform": {"style": "arb", "data": "shape"},
        }
        if flat_top
        else {"style": "arb", "data": "shape"},
        "ro_ch": 0,
        "ro_length": 3.0,
    }
    source = core.ModuleCfgFactory.from_raw(raw, context=context)
    native = ModuleCfgFactory.from_core(source, context=context)
    assert isinstance(native, PulseReadoutCfg)
    waveform = (
        native.waveform.raise_waveform
        if isinstance(native.waveform, FlatTopWaveformCfg)
        else native.waveform
    )
    assert isinstance(waveform, ArbWaveformCfg)
    assert waveform.path == (first / "shape.npz").resolve().as_posix()
    assert waveform.length == 0.5
    with pytest.raises(ValueError, match="assets"):
        ModuleCfgFactory.from_core(source, context=None)


def _weighted_readout(
    tmp_path: Path, time: list[float], idata: list[float], qdata: list[float]
) -> PulseReadoutCfg:
    path = tmp_path / "weights.npz"
    np.savez(path, time=time, idata=idata, qdata=qdata)
    cfg = _make_pulse_ro_cfg(ch=0)
    cfg.weights = ArbWaveformCfg(data="weights", path=path.as_posix())
    return cfg


def _compile_weighted(cfg: PulseReadoutCfg) -> TimelineProgramV2:
    soccfg = load_soccfg()
    soccfg["readouts"][0]["has_weights"] = True
    return compile_modules(soccfg, modules=[cfg.build("readout")])


def test_weights_asset_is_sampled_from_the_adc_window_start(tmp_path: Path) -> None:
    window = 8 / RO_MHZ
    cfg = _weighted_readout(tmp_path, [0.0, window], [0.0, 0.8], [0.5, -0.5])
    cfg.ro_length = window
    # The weight axis follows the ADC window, not the generator pulse.
    cfg.trig_offset = 0.3
    cfg.pre_delay = 0.2

    readout = _compile_weighted(cfg).ro_chs[0]

    ramp = np.arange(8) / 8
    expected = np.rint(32766 * np.stack([0.8 * ramp, 0.5 - ramp], axis=-1))
    assert readout["length"] == 8
    assert readout["weights"].dtype == np.int16
    np.testing.assert_array_equal(readout["weights"], expected)


def test_real_weights_leave_the_quadrature_column_zero(tmp_path: Path) -> None:
    window = 4 / RO_MHZ
    cfg = _weighted_readout(tmp_path, [0.0, window], [1.0, 1.0], [0.0, 0.0])
    cfg.ro_length = window

    weights = _compile_weighted(cfg).ro_chs[0]["weights"]

    np.testing.assert_array_equal(weights, [[32766, 0]] * 4)


@pytest.mark.parametrize(
    ("asset_samples", "window_samples", "accepted"),
    [(9.0, 10.0, True), (10.6, 10.0, True), (9.2, 10.4, False), (12.0, 10.0, False)],
)
def test_weights_must_match_the_window_within_one_adc_sample(
    tmp_path: Path, asset_samples: float, window_samples: float, accepted: bool
) -> None:
    cfg = _weighted_readout(
        tmp_path, [0.0, asset_samples / RO_MHZ], [1.0, 1.0], [0.0, 0.0]
    )
    cfg.ro_length = window_samples / RO_MHZ

    if accepted:
        readout = _compile_weighted(cfg).ro_chs[0]
        assert len(readout["weights"]) == readout["length"] == 10
    else:
        with pytest.raises(ValueError, match="ADC 0.*'weights'.*ro_length"):
            _compile_weighted(cfg)


def test_ro_length_override_is_the_window_compared_with_weights(
    tmp_path: Path,
) -> None:
    window = 8 / RO_MHZ
    cfg = _weighted_readout(tmp_path, [0.0, window], [1.0, 1.0], [0.0, 0.0])
    cfg.ro_length = window
    soccfg = load_soccfg()
    soccfg["readouts"][0]["has_weights"] = True

    with pytest.raises(ValueError, match="ro_length"):
        compile_modules(
            soccfg, modules=[PulseReadout("readout", cfg, ro_length=2 * window)]
        )


def test_readout_without_weights_keeps_uniform_integration() -> None:
    assert _compile_weighted(_make_pulse_ro_cfg(ch=0)).ro_chs[0]["weights"] is None


def test_weights_asset_binds_to_the_capture_and_projects_back_to_its_key(
    tmp_path: Path,
) -> None:
    np.savez(
        tmp_path / "ro_weight.npz", time=[0.0, 1.0], idata=[1.0, 1.0], qdata=[0.0, 0.0]
    )
    context = core.CfgValidationContext(assets=ArbWaveformDatabase.info_at(tmp_path))
    raw: core.CfgInputMap = {
        "type": "readout/pulse",
        "gen_ch": 1,
        "nqz": 1,
        "freq": 700.0,
        "gain": 0.4,
        "waveform": {"style": "const", "length": 2.0},
        "ro_ch": 0,
        "ro_length": 1.0,
        "weights": {"style": "arb", "data": "ro_weight"},
    }
    source = core.ModuleCfgFactory.from_raw(raw, context=context)

    native = ModuleCfgFactory.from_core(source, context=context)

    assert isinstance(native, PulseReadoutCfg)
    assert native.weights == ArbWaveformCfg(
        data="ro_weight", path=(tmp_path / "ro_weight.npz").resolve().as_posix()
    )
    spec = ModuleCfgFactory.to_spec(native)
    assert spec == core.module_spec_from_raw(raw)
