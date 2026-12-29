import numpy as np
import pytest
from qick.asm_v2 import QickParam, QickProgramV2
from zcu_tools.program.v2.sweep import SweepCfg
from zcu_tools.program.v2.utils import (
    generator_frequencies_from_words,
    param2str,
    readout_frequencies_from_words,
    sweep2param,
)

from tests.program._profiles import load_soccfg


def test_sweep2param():
    cfg = SweepCfg(start=1.0, stop=5.0, expts=5, step=1.0)
    param = sweep2param("test_sweep", cfg)
    assert isinstance(param, QickParam)
    assert param.start == 1.0
    assert param.maxval() == 5.0
    assert param.minval() == 1.0


def test_param2str():
    # regular float
    assert param2str(3.14159) == "3.142"

    # integer
    assert param2str(10) == "10.000"

    # Format a QickParam without a sweep.
    param_no_sweep = QickParam(start=2.5, spans={})
    assert param2str(param_no_sweep) == "2.500"

    # Format a swept QickParam by its start and stop values.
    cfg = SweepCfg(start=1.0, stop=5.0, expts=5, step=1.0)
    param_sweep = sweep2param("test_sweep", cfg)
    assert param2str(param_sweep) == "sweep(1.000, 5.000)"


@pytest.mark.parametrize(
    ("freq_mhz", "nqz", "mixer_freq"),
    [
        (6000.0, 2, None),
        (6000.0, 2, 5000.123),
        # Generator words above 2**31: a high plain word, then a negative
        # DDS offset below the mixer.
        (7000.0, 1, None),
        (4900.0, 1, 5000.123),
    ],
)
def test_compiled_frequency_words_decode_to_the_programmed_frequency(
    freq_mhz: float, nqz: int, mixer_freq: float | None
) -> None:
    soccfg = load_soccfg(n_gens=1, n_readouts=1)
    soccfg["gens"][0]["has_mixer"] = mixer_freq is not None
    prog = QickProgramV2(soccfg)
    prog.declare_gen(0, nqz=nqz, mixer_freq=mixer_freq, ro_ch=0)
    prog.declare_readout(0, length=100)
    prog.add_pulse(
        0,
        "probe",
        ro_ch=0,
        style="const",
        freq=freq_mhz,
        phase=0.0,
        gain=0.5,
        length=1.0,
    )
    prog.add_readoutconfig(0, "adc", freq=freq_mhz, gen_ch=0)
    gen_word = int(prog.pulses["probe"].waveforms[0].freq.start) % 2**32
    ro_word = int(prog.pulses["adc"].waveforms[0].freq.start) % 2**32

    generator = generator_frequencies_from_words(
        soccfg,
        np.array([gen_word], dtype=np.int64),
        gen_ch=0,
        rounded_mixer_mhz=float(
            prog.gen_chs[0].get("mixer_freq", {}).get("rounded", 0)
        ),
        absolute_freqs=prog.ABSOLUTE_FREQS,
    )
    readout = readout_frequencies_from_words(
        soccfg,
        np.array([ro_word], dtype=np.int64),
        ro_ch=0,
        reference_freq_mhz=np.array([freq_mhz]),
        flip_downconversion=prog.FLIP_DOWNCONVERSION,
    )

    assert generator == pytest.approx([freq_mhz], abs=1e-5)
    assert readout == pytest.approx([freq_mhz], abs=1e-5)
