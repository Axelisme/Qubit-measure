"""Per-axis native IQ offset at the compiled shot-sums seam."""

import numpy as np
import pytest
from zcu_tools.program.v2 import IQ, TimelineBuilder, shot_sums
from zcu_tools.program.v2.modules import ConstWaveformCfg, PulseReadout
from zcu_tools.program.v2.read_axes import product_sums

from tests.program._profiles import load_soccfg
from tests.program._shot_reduction import reduce_round
from tests.program._timeline import compile_modules
from tests.program.v2._mux_support import AcquisitionSoc, mux_soccfg, native_mux


def pulse_readout(name: str = "readout", *, channel: int = 0) -> PulseReadout:
    return PulseReadout.Cfg(
        gen_ch=channel,
        ro_ch=channel,
        nqz=1,
        freq=100.0,
        gain=0.1,
        waveform=ConstWaveformCfg(length=0.1),
        ro_length=1.0,
    ).build(name)


def test_pulse_iq_corrects_both_components_by_default_without_mutating_shots() -> None:
    soccfg = load_soccfg()
    soccfg["readouts"][0]["iq_offset"] = 4.0
    program = compile_modules(soccfg, [pulse_readout()])
    raw_iq = {0: np.array([[[[5.0, 6.0]], [[7.0, 2.0]]]])}
    corrected = shot_sums(program, (IQ("readout"),))
    uncorrected = shot_sums(program, (IQ("readout", offset_corrected=False),))
    # Corrected shots are (1, 2) and (3, -2). The second reduction reuses
    # the same input to verify that subtraction did not modify it.
    np.testing.assert_array_equal(
        reduce_round(corrected, raw_iq), [[2, 4, 0, 10, -4, 8]]
    )
    np.testing.assert_array_equal(
        reduce_round(uncorrected, raw_iq), [[2, 12, 8, 74, 44, 40]]
    )


@pytest.mark.parametrize(
    ("frequency_kind", "raw_shots", "raw_moments"),
    [
        ("channel-center", [[9, 10], [11, 6]], [2, 20, 16, 202, 156, 136]),
        ("away-from-center", [[5, 6], [7, 2]], [2, 12, 8, 74, 44, 40]),
    ],
)
def test_single_tone_mux_uses_compiled_pfb_offset(
    monkeypatch: pytest.MonkeyPatch,
    frequency_kind: str,
    raw_shots: list[list[int]],
    raw_moments: list[int],
) -> None:
    soccfg = mux_soccfg()
    adc = soccfg["readouts"][4]
    adc["iq_offset"] = 4.0
    cfg = native_mux((4,), mixer_freq=0.0)
    # The fixture's center at DC subtracts input and output offsets; away
    # from the center, only the output offset is at DC.
    cfg.tones[0].freq = 0.0 if frequency_kind == "channel-center" else adc["f_dds"] / 8
    program = compile_modules(soccfg, [cfg.build("readout")], reps=2)
    soc = AcquisitionSoc(soccfg.get_cfg())
    length = program.get_time_axis(0, length_only=True)
    assert isinstance(length, int)
    raw = np.array(raw_shots, dtype=np.int64) * length
    monkeypatch.setattr(soc, "poll_data", lambda: [(2, ([raw], {}))])
    reducer = shot_sums(program, (IQ("readout"),))
    corrected = program.acquire_reduced(soc, reducer=reducer, progress=False)
    np.testing.assert_array_equal(corrected, [2, 4, 0, 10, -4, 8])
    uncorrected = shot_sums(program, (IQ("readout", offset_corrected=False),))
    np.testing.assert_array_equal(
        program.acquire_reduced(soc, reducer=uncorrected, progress=False), raw_moments
    )


@pytest.mark.parametrize(("correct_post", "cross"), [(True, -13), (False, 3)])
def test_dual_read_corrects_each_axis_before_cubic_and_joint_products(
    correct_post: bool, cross: int
) -> None:
    soccfg = load_soccfg()
    soccfg["readouts"][0]["iq_offset"] = 4.0
    builder = TimelineBuilder(soccfg, reps=2)
    readout = pulse_readout()
    builder.emit(readout, tag="pre")
    builder.timeline_inc(2.0)
    builder.emit(readout, tag="post")
    reducer = product_sums(
        builder.build(), [IQ("pre", order=3), IQ("post", offset_corrected=correct_post)]
    )
    raw = {0: np.array([[[[5.0, 6.0], [8.0, 6.0]], [[7.0, 2.0], [7.0, -1.0]]]])}
    sums = reduce_round(reducer, raw)
    # Pre shots are (1, 2) and (3, -2). Post Q becomes (2, -5) only if enabled.
    np.testing.assert_array_equal(
        sums[..., :, IQ.ONE], [[2, 4, 0, 10, -4, 8, 28, -16, 16, 0]]
    )
    np.testing.assert_array_equal(sums[..., IQ.I, IQ.Q], [cross])


def test_joint_tones_use_their_own_configured_pfb_offsets() -> None:
    soccfg = mux_soccfg()
    first, second = 4, 1
    soccfg["readouts"][first]["iq_offset"] = 4.0
    soccfg["readouts"][second]["iq_offset"] = 2.0
    cfg = native_mux((first, second), mixer_freq=0.0)
    cfg.tones[0].freq = 0.0
    cfg.tones[1].freq = soccfg["readouts"][second]["f_dds"] / 8
    program = compile_modules(soccfg, [cfg.build("readout")], reps=2)
    reducer = shot_sums(program, (IQ("readout", tone=1), IQ("readout", tone=0)))
    raw = {ch: np.zeros((1, 2, 1, 2)) for ch in (first, second)}
    with pytest.raises(RuntimeError, match=f"ADC {second}.*PFB registers"):
        reduce_round(reducer, raw)

    soc = AcquisitionSoc(soccfg.get_cfg())
    sums = program.acquire_reduced(soc, reducer=reducer, progress=False)
    # The transport sends (2, -2) on the off-center second tone and (5, -5)
    # on the centered first. They become (0, -4) and (-3, -13), respectively.
    assert sums is not None
    np.testing.assert_array_equal(sums[:, IQ.ONE], [2, 0, -8, 0, 0, 32])
    np.testing.assert_array_equal(sums[IQ.ONE, :], [2, -6, -26, 18, 78, 338])
    assert sums[IQ.Q, IQ.I] == 24


@pytest.mark.parametrize("offset", [None, float("nan")])
def test_corrected_iq_rejects_unavailable_adc_offset(offset: float | None) -> None:
    soccfg = load_soccfg()
    adc = soccfg["readouts"][0]
    if offset is None:
        del adc["iq_offset"]
    else:
        adc["iq_offset"] = offset
    program = compile_modules(soccfg, [pulse_readout()])
    reducer = shot_sums(program, [IQ("readout")])
    with pytest.raises(RuntimeError, match="ADC 0.*IQ offset"):
        reduce_round(reducer, {0: np.zeros((1, 1, 1, 2))})


def test_corrected_iq_rejects_edge_counting() -> None:
    program = compile_modules(load_soccfg(), [pulse_readout()])
    # Other transport contracts likewise set the edge-counting declaration on
    # the built fixture because PulseReadout does not expose that native option.
    program.ro_chs[0]["edge_counting"] = True
    with pytest.raises(ValueError, match="edge counting"):
        shot_sums(program, (IQ("readout", offset_corrected=True),))


def test_corrected_iq_rejects_registered_shot_masks() -> None:
    builder = TimelineBuilder(load_soccfg(), reps=2)
    readout = pulse_readout()
    builder.emit(readout, tag="keep")
    builder.timeline_inc(2.0)
    builder.emit(readout, tag="data")
    builder.register_shot_mask_source({0: [0]}, lambda iq: iq[0][..., 0, 0] > 0)
    with pytest.raises(ValueError, match="shot masks"):
        shot_sums(builder.build(), (IQ("data", offset_corrected=True),))
