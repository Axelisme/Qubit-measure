"""Core module validation and runtime knob contracts."""

from copy import deepcopy

import pytest
from pydantic import TypeAdapter, ValidationError
from zcu_tools.cfg_model import (
    BathResetCfg,
    CfgInputMap,
    CfgInputValue,
    CfgValidationContext,
    ConstWaveformCfg,
    GaussWaveformCfg,
    ModuleCfgFactory,
    MuxReadoutCfg,
    MuxReadoutSpec,
    PulseCfg,
    PulseReadoutCfg,
    PulseResetCfg,
    PulseSpec,
    ResetCfg,
    TwoPulseResetCfg,
    module_spec_from_raw,
)

from ._support import Resolver, mux_raw


def _make_cfg(length=0.2, pre=0.0, post=0.0):
    return PulseCfg(
        waveform=ConstWaveformCfg(length=length),
        ch=0,
        nqz=1,
        freq=5000.0,
        phase=0.0,
        gain=0.3,
        pre_delay=pre,
        post_delay=post,
    )


def test_pulsecfg_validates_nqz():
    with pytest.raises(ValidationError, match="nqz"):
        PulseCfg.model_validate(
            {
                "waveform": ConstWaveformCfg(length=0.1),
                "ch": 0,
                "nqz": 3,
                "freq": 5000.0,
                "gain": 0.3,
            }
        )


def test_pulsecfg_set_param_gain_freq_phase():
    cfg = _make_cfg()
    cfg.set_param("gain", 0.9)
    cfg.set_param("freq", 5100.0)
    cfg.set_param("phase", 45.0)
    assert cfg.gain == 0.9
    assert cfg.freq == 5100.0
    assert cfg.phase == 45.0


def test_pulsecfg_set_param_length_delegates_to_waveform():
    cfg = _make_cfg(length=0.2)
    cfg.set_param("length", 0.5)
    assert cfg.waveform.length == 0.5


def test_pulsecfg_set_param_unknown_rejected():
    cfg = _make_cfg()
    with pytest.raises(ValueError, match="Unknown parameter: ch"):
        cfg.set_param("ch", 1)


def _readout_raw() -> dict[str, CfgInputValue]:
    return {
        "type": "readout/pulse",
        "gen_ch": 3,
        "nqz": 1,
        "freq": 700.0,
        "gain": 0.8,
        "waveform": {"style": "const", "length": 0.5},
        "ro_ch": 0,
        "ro_length": 2.0,
    }


def test_flat_readout_factory_and_knobs_are_isolated():
    raw = _readout_raw()
    before = deepcopy(raw)
    cfg = ModuleCfgFactory.from_raw(raw)
    assert isinstance(cfg, PulseReadoutCfg)
    assert (cfg.gen_ch, cfg.ro_ch, cfg.freq) == (3, 0, 700.0)
    for name, value in [
        ("freq", 800.0),
        ("gain", 0.3),
        ("length", 1.0),
        ("ro_length", 3.0),
    ]:
        cfg.set_param(name, value)
    assert (cfg.freq, cfg.gain, cfg.waveform.length, cfg.ro_length) == (
        800.0,
        0.3,
        1.0,
        3.0,
    )
    with pytest.raises(ValueError, match="Unknown parameter: ro_freq"):
        cfg.set_param("ro_freq", 900.0)
    assert raw == before


@pytest.mark.parametrize(
    "raw",
    [
        {
            "type": "readout/pulse",
            "pulse_cfg": {
                "type": "pulse",
                "ch": 0,
                "nqz": 1,
                "freq": 100.0,
                "gain": 0.5,
                "waveform": {"style": "const", "length": 0.5},
            },
            "ro_cfg": {"type": "readout/direct", "ro_ch": 0, "ro_length": 1.0},
        },
        {**_readout_raw(), "ro_freq": 100.0},
    ],
)
def test_readout_rejects_nested_or_independent_adc_frequency(raw: CfgInputMap):
    with pytest.raises(ValueError, match="extra_forbidden|Field required"):
        ModuleCfgFactory.from_raw(raw)


_RESET_ADAPTER: TypeAdapter[ResetCfg] = TypeAdapter(ResetCfg)


def _reset_pulse_dict(ch=1, freq=4000.0, length=0.2, gain=0.5) -> CfgInputMap:
    return {
        "type": "pulse",
        "waveform": {"style": "const", "length": length},
        "ch": ch,
        "nqz": 1,
        "freq": freq,
        "gain": gain,
    }


def _make_reset_pulse_cfg(ch=1, freq=4000.0, length=0.2, gain=0.5):
    return PulseCfg(
        waveform=ConstWaveformCfg(length=length),
        ch=ch,
        nqz=1,
        freq=freq,
        gain=gain,
    )


def _make_reset_pi2_cfg():
    return PulseCfg(
        waveform=GaussWaveformCfg(length=0.1, sigma=0.025),
        ch=2,
        nqz=1,
        freq=4000.0,
        gain=0.5,
    )


class TestPulseResetCfg:
    def test_pulse_cfg_as_string_uses_typed_context(self):
        resolver = Resolver()
        pulse = PulseSpec(
            ch=1,
            nqz=1,
            freq=4000.0,
            gain=0.5,
            waveform=ConstWaveformCfg(length=0.2),
        )
        resolver.modules["my_pulse"] = pulse
        raw: CfgInputMap = {"type": "reset/pulse", "pulse_cfg": "my_pulse"}
        input_before = deepcopy(raw)
        spec_before = pulse.model_dump()

        cfg = ModuleCfgFactory.from_raw(
            raw, context=CfgValidationContext(modules=resolver)
        )

        assert isinstance(cfg, PulseResetCfg)
        assert isinstance(cfg.pulse_cfg, PulseCfg)
        assert cfg.pulse_cfg.ch == 1
        assert cfg.pulse_cfg.freq == 4000.0
        assert cfg.pulse_cfg.gain == 0.5
        assert cfg.pulse_cfg.waveform.length == 0.2
        cfg.set_param("gain", 0.9)
        cfg.set_param("length", 0.5)
        assert raw == input_before
        assert pulse.model_dump() == spec_before

    def _dict(self) -> CfgInputMap:
        return {"type": "reset/pulse", "pulse_cfg": _reset_pulse_dict()}

    def test_validate_basic(self):
        cfg = PulseResetCfg.model_validate(self._dict())
        assert isinstance(cfg, PulseResetCfg)
        assert isinstance(cfg.pulse_cfg, PulseCfg)
        assert cfg.pulse_cfg.ch == 1

    def test_validate_pulse_cfg_freq(self):
        cfg = PulseResetCfg.model_validate(self._dict())
        assert cfg.pulse_cfg.freq == 4000.0

    def test_module_adapter_dispatch(self):
        cfg = ModuleCfgFactory.from_raw(self._dict())
        assert isinstance(cfg, PulseResetCfg)
        assert isinstance(cfg.pulse_cfg, PulseCfg)

    def test_set_param_gain(self):
        cfg = PulseResetCfg(pulse_cfg=_make_reset_pulse_cfg())
        cfg.set_param("gain", 0.9)
        assert cfg.pulse_cfg.gain == 0.9

    def test_set_param_freq(self):
        cfg = PulseResetCfg(pulse_cfg=_make_reset_pulse_cfg())
        cfg.set_param("freq", 5000.0)
        assert cfg.pulse_cfg.freq == 5000.0

    def test_set_param_length(self):
        cfg = PulseResetCfg(pulse_cfg=_make_reset_pulse_cfg(length=0.2))
        cfg.set_param("length", 0.5)
        assert cfg.pulse_cfg.waveform.length == 0.5

    def test_set_param_unknown_raises(self):
        cfg = PulseResetCfg(pulse_cfg=_make_reset_pulse_cfg())
        with pytest.raises(ValueError, match="Unknown parameter: ro_ch"):
            cfg.set_param("ro_ch", 0)


class TestTwoPulseResetCfg:
    def test_pulse_cfgs_as_strings_use_typed_context(self):
        resolver = Resolver()
        pulse = PulseSpec(
            ch=1,
            nqz=1,
            freq=4000.0,
            gain=0.5,
            waveform=ConstWaveformCfg(length=0.2),
        )
        resolver.modules["p1"] = pulse
        resolver.modules["p2"] = pulse
        raw: CfgInputMap = {
            "type": "reset/two_pulse",
            "pulse1_cfg": "p1",
            "pulse2_cfg": "p2",
        }
        input_before = deepcopy(raw)
        spec_before = pulse.model_dump()

        cfg = ModuleCfgFactory.from_raw(
            raw, context=CfgValidationContext(modules=resolver)
        )

        assert isinstance(cfg, TwoPulseResetCfg)
        for child in (cfg.pulse1_cfg, cfg.pulse2_cfg):
            assert isinstance(child, PulseCfg)
            assert child.ch == 1
            assert child.freq == 4000.0
            assert child.gain == 0.5
            assert child.waveform.length == 0.2
        cfg.set_param("gain1", 0.9)
        cfg.pulse1_cfg.set_param("length", 0.5)
        assert cfg.pulse2_cfg.gain == 0.5
        assert cfg.pulse2_cfg.waveform.length == 0.2
        assert raw == input_before
        assert pulse.model_dump() == spec_before

    def _dict(self) -> CfgInputMap:
        return {
            "type": "reset/two_pulse",
            "pulse1_cfg": _reset_pulse_dict(ch=1, freq=4000.0, length=0.2),
            "pulse2_cfg": _reset_pulse_dict(ch=2, freq=3000.0, length=0.3),
        }

    def test_validate_basic(self):
        cfg = TwoPulseResetCfg.model_validate(self._dict())
        assert isinstance(cfg, TwoPulseResetCfg)
        assert isinstance(cfg.pulse1_cfg, PulseCfg)
        assert isinstance(cfg.pulse2_cfg, PulseCfg)

    def test_preserves_individual_channels(self):
        cfg = TwoPulseResetCfg.model_validate(self._dict())
        assert cfg.pulse1_cfg.ch == 1
        assert cfg.pulse2_cfg.ch == 2

    def test_module_adapter_dispatch(self):
        cfg = ModuleCfgFactory.from_raw(self._dict())
        assert isinstance(cfg, TwoPulseResetCfg)
        assert isinstance(cfg.pulse1_cfg, PulseCfg)
        assert isinstance(cfg.pulse2_cfg, PulseCfg)

    def test_set_param_gain1(self):
        cfg = TwoPulseResetCfg(
            pulse1_cfg=_make_reset_pulse_cfg(), pulse2_cfg=_make_reset_pulse_cfg(ch=2)
        )
        cfg.set_param("gain1", 0.1)
        assert cfg.pulse1_cfg.gain == 0.1

    def test_set_param_gain2(self):
        cfg = TwoPulseResetCfg(
            pulse1_cfg=_make_reset_pulse_cfg(), pulse2_cfg=_make_reset_pulse_cfg(ch=2)
        )
        cfg.set_param("gain2", 0.2)
        assert cfg.pulse2_cfg.gain == 0.2

    def test_set_param_freq1(self):
        cfg = TwoPulseResetCfg(
            pulse1_cfg=_make_reset_pulse_cfg(), pulse2_cfg=_make_reset_pulse_cfg(ch=2)
        )
        cfg.set_param("freq1", 5000.0)
        assert cfg.pulse1_cfg.freq == 5000.0

    def test_set_param_freq2(self):
        cfg = TwoPulseResetCfg(
            pulse1_cfg=_make_reset_pulse_cfg(), pulse2_cfg=_make_reset_pulse_cfg(ch=2)
        )
        cfg.set_param("freq2", 5000.0)
        assert cfg.pulse2_cfg.freq == 5000.0

    def test_set_param_length_sets_both(self):
        cfg = TwoPulseResetCfg(
            pulse1_cfg=_make_reset_pulse_cfg(length=0.2),
            pulse2_cfg=_make_reset_pulse_cfg(ch=2, length=0.3),
        )
        cfg.set_param("length", 0.5)
        assert cfg.pulse1_cfg.waveform.length == 0.5
        assert cfg.pulse2_cfg.waveform.length == 0.5

    def test_set_param_unknown_raises(self):
        cfg = TwoPulseResetCfg(
            pulse1_cfg=_make_reset_pulse_cfg(), pulse2_cfg=_make_reset_pulse_cfg(ch=2)
        )
        with pytest.raises(ValueError, match="Unknown parameter: unknown"):
            cfg.set_param("unknown", 0)


class TestBathResetCfg:
    def test_cfgs_as_strings_use_typed_context(self):
        resolver = Resolver()
        pulse = PulseSpec(
            ch=1,
            nqz=1,
            freq=4000.0,
            gain=0.5,
            waveform=ConstWaveformCfg(length=0.2),
        )
        resolver.modules["res_pulse"] = pulse
        resolver.modules["qub_pulse"] = pulse
        resolver.modules["pi2_pulse"] = pulse
        raw: CfgInputMap = {
            "type": "reset/bath",
            "cavity_tone_cfg": "res_pulse",
            "qubit_tone_cfg": "qub_pulse",
            "pi2_cfg": "pi2_pulse",
        }
        input_before = deepcopy(raw)
        spec_before = pulse.model_dump()

        cfg = ModuleCfgFactory.from_raw(
            raw, context=CfgValidationContext(modules=resolver)
        )

        assert isinstance(cfg, BathResetCfg)
        for child in (cfg.cavity_tone_cfg, cfg.qubit_tone_cfg, cfg.pi2_cfg):
            assert isinstance(child, PulseCfg)
            assert child.ch == 1
            assert child.freq == 4000.0
            assert child.gain == 0.5
            assert child.waveform.length == 0.2
        cfg.set_param("res_gain", 0.9)
        cfg.cavity_tone_cfg.set_param("length", 0.5)
        assert cfg.qubit_tone_cfg.gain == 0.5
        assert cfg.qubit_tone_cfg.waveform.length == 0.2
        assert cfg.pi2_cfg.gain == 0.5
        assert cfg.pi2_cfg.waveform.length == 0.2
        assert raw == input_before
        assert pulse.model_dump() == spec_before

    def _dict(self) -> CfgInputMap:
        return {
            "type": "reset/bath",
            "cavity_tone_cfg": _reset_pulse_dict(ch=1, freq=5000.0, length=5.0),
            "qubit_tone_cfg": _reset_pulse_dict(ch=2, freq=4000.0, length=5.0),
            "pi2_cfg": {
                "type": "pulse",
                "waveform": {"style": "gauss", "length": 0.1, "sigma": 0.025},
                "ch": 2,
                "nqz": 1,
                "freq": 4000.0,
                "gain": 0.5,
            },
        }

    def test_validate_basic(self):
        cfg = BathResetCfg.model_validate(self._dict())
        assert isinstance(cfg, BathResetCfg)
        assert isinstance(cfg.cavity_tone_cfg, PulseCfg)
        assert isinstance(cfg.qubit_tone_cfg, PulseCfg)
        assert isinstance(cfg.pi2_cfg, PulseCfg)

    def test_module_adapter_dispatch(self):
        cfg = ModuleCfgFactory.from_raw(self._dict())
        assert isinstance(cfg, BathResetCfg)

    def test_set_param_qub_gain(self):
        cfg = BathResetCfg(
            cavity_tone_cfg=_make_reset_pulse_cfg(ch=1),
            qubit_tone_cfg=_make_reset_pulse_cfg(ch=2),
            pi2_cfg=_make_reset_pi2_cfg(),
        )
        cfg.set_param("qub_gain", 0.1)
        assert cfg.qubit_tone_cfg.gain == 0.1

    def test_set_param_qub_freq(self):
        cfg = BathResetCfg(
            cavity_tone_cfg=_make_reset_pulse_cfg(ch=1),
            qubit_tone_cfg=_make_reset_pulse_cfg(ch=2, freq=4000.0),
            pi2_cfg=_make_reset_pi2_cfg(),
        )
        cfg.set_param("qub_freq", 4500.0)
        assert cfg.qubit_tone_cfg.freq == 4500.0

    def test_set_param_res_gain(self):
        cfg = BathResetCfg(
            cavity_tone_cfg=_make_reset_pulse_cfg(ch=1),
            qubit_tone_cfg=_make_reset_pulse_cfg(ch=2),
            pi2_cfg=_make_reset_pi2_cfg(),
        )
        cfg.set_param("res_gain", 0.9)
        assert cfg.cavity_tone_cfg.gain == 0.9

    def test_set_param_res_freq(self):
        cfg = BathResetCfg(
            cavity_tone_cfg=_make_reset_pulse_cfg(ch=1, freq=5000.0),
            qubit_tone_cfg=_make_reset_pulse_cfg(ch=2),
            pi2_cfg=_make_reset_pi2_cfg(),
        )
        cfg.set_param("res_freq", 5500.0)
        assert cfg.cavity_tone_cfg.freq == 5500.0

    def test_set_param_qub_length(self):
        cfg = BathResetCfg(
            cavity_tone_cfg=_make_reset_pulse_cfg(ch=1, length=5.0),
            qubit_tone_cfg=_make_reset_pulse_cfg(ch=2, length=5.0),
            pi2_cfg=_make_reset_pi2_cfg(),
        )
        cfg.set_param("qub_length", 3.0)
        assert cfg.qubit_tone_cfg.waveform.length == 3.0

    def test_set_param_res_length(self):
        cfg = BathResetCfg(
            cavity_tone_cfg=_make_reset_pulse_cfg(ch=1, length=5.0),
            qubit_tone_cfg=_make_reset_pulse_cfg(ch=2, length=5.0),
            pi2_cfg=_make_reset_pi2_cfg(),
        )
        cfg.set_param("res_length", 7.0)
        assert cfg.cavity_tone_cfg.waveform.length == 7.0

    def test_set_param_pi2_phase(self):
        cfg = BathResetCfg(
            cavity_tone_cfg=_make_reset_pulse_cfg(ch=1),
            qubit_tone_cfg=_make_reset_pulse_cfg(ch=2),
            pi2_cfg=_make_reset_pi2_cfg(),
        )
        cfg.set_param("pi2_phase", 90.0)
        assert cfg.pi2_cfg.phase == 90.0

    def test_set_param_unknown_raises(self):
        cfg = BathResetCfg(
            cavity_tone_cfg=_make_reset_pulse_cfg(ch=1),
            qubit_tone_cfg=_make_reset_pulse_cfg(ch=2),
            pi2_cfg=_make_reset_pi2_cfg(),
        )
        with pytest.raises(ValueError, match="Unknown parameter: unknown"):
            cfg.set_param("unknown", 0)


class TestResetCfgAdapter:
    def test_dispatch_pulse(self):
        cfg = _RESET_ADAPTER.validate_python(
            {"type": "reset/pulse", "pulse_cfg": _reset_pulse_dict()}
        )
        assert isinstance(cfg, PulseResetCfg)


@pytest.mark.parametrize("count", [1, 8])
def test_mux_numeric_cfg_preserves_order_and_list_serialization(count: int):
    from zcu_tools import cfg_model

    from ._support import mux_raw

    raw = mux_raw(count)
    cfg = cfg_model.ModuleCfgFactory.from_raw(raw)
    assert isinstance(cfg, cfg_model.MuxReadoutCfg)
    tones = raw["tones"]
    assert isinstance(tones, list)
    expected = []
    for tone in tones:
        assert isinstance(tone, dict)
        expected.append({**tone, "label": ""})
    assert cfg.to_dict()["tones"] == expected
    assert isinstance(cfg.model_dump()["tones"], list)
    assert (cfg.pre_delay, cfg.post_delay, cfg.trig_offset) == (0.0, 0.0, 0.0)
    cfg.tones[0].freq = -100.0
    assert cfg_model.ModuleCfgFactory.from_raw(raw).to_dict()["tones"] == expected


def test_mux_labels_default_and_round_trip_through_spec_and_materialization() -> None:
    spec = MuxReadoutSpec.model_validate(mux_raw(3))
    assert [tone.get("label") for tone in spec.model_dump()["tones"]] == ["", "", ""]

    authored = spec.model_dump()
    for tone, label in zip(authored["tones"], ["共振腔", "", "共振腔"], strict=True):
        tone["label"] = label
    spec = MuxReadoutSpec.model_validate(authored)
    restored = MuxReadoutSpec.model_validate_json(spec.model_dump_json())
    resolver = Resolver()
    resolver.modules["MG.readout.rf"] = restored
    cfg = ModuleCfgFactory.from_raw(
        "MG.readout.rf", context=CfgValidationContext(modules=resolver)
    )
    assert isinstance(cfg, MuxReadoutCfg)
    assert cfg.to_dict() == restored.to_dict()
    assert [tone.label for tone in cfg.tones] == ["共振腔", "", "共振腔"]
    assert [tone.freq for tone in cfg.tones] == [6020.0, 5980.0, 5940.0]
    assert (
        MuxReadoutCfg.model_validate_json(cfg.model_dump_json()).to_dict()
        == cfg.to_dict()
    )

    for invalid in (None, 1, True):
        authored["tones"][0]["label"] = invalid
        with pytest.raises(ValidationError, match="label"):
            MuxReadoutSpec.model_validate(authored)


def test_readout_weights_are_written_only_when_set() -> None:
    raw: CfgInputMap = {
        "type": "readout/pulse",
        "waveform": {"style": "const", "length": 1.0},
        "gen_ch": 0,
        "nqz": 1,
        "freq": 700.0,
        "gain": 0.1,
        "ro_ch": 0,
        "ro_length": 1.0,
    }
    weights = {"style": "arb", "data": "ro_weight"}

    # An omitted field keeps files readable by versions without weights.
    assert "weights" not in module_spec_from_raw(raw).model_dump(mode="python")
    weighted = module_spec_from_raw({**raw, "weights": weights})
    assert weighted.model_dump(mode="python")["weights"] == weights
