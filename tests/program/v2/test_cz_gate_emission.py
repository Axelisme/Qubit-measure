"""A persisted two-line gate plays through the public timeline builder."""

from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from qick.asm_v2 import QickSweep1D
from ruamel.yaml import YAML
from zcu_tools.core.waveform_format import WaveformFile, WaveformSamples, encode_npz
from zcu_tools.program.v2 import CZGate, ModuleCfgFactory, Pulse, TimelineBuilder
from zcu_tools.program.v2.modules import ArbWaveformCfg
from zcu_tools.resources.context.library import ModuleLibrary

from tests.program._profiles import load_soccfg
from tests.program._timing_expectations import generator_duration, tproc_ceil
from tests.program.v2.timing_support import waves
from tests.program.v2.wave_observations import analyze, executed_words


def gate_library(path: Path, *, posts: tuple[float, float]) -> ModuleLibrary:
    first = {
        "type": "pulse",
        "ch": 0,
        "nqz": 1,
        "freq": 1000.0,
        "gain": 0.1,
        "phase": 17.0,
        "pre_delay": 0.01,
        "post_delay": posts[0],
        "waveform": {"style": "const", "length": 0.101},
    }
    YAML().dump(
        {
            "format": "zcu.module-library",
            "format_version": "2.1",
            "components": {
                "coupler": {
                    "gates": {
                        "cz": {
                            "type": "gate/cz",
                            "qubit1": "Q1",
                            "qubit2": "Q2",
                            "pulse_qubit1": first,
                            "pulse_qubit2": {
                                **first,
                                "ch": 1,
                                "phase": 61.0,
                                "post_delay": posts[1],
                            },
                            "correction_qubit1_deg": 30.0,
                            "correction_qubit2_deg": -12.0,
                        }
                    },
                }
            },
        },
        path,
    )
    return ModuleLibrary(path)


@pytest.mark.parametrize("posts", [(0.001, 0.04), (0.04, 0.001)])
def test_persisted_cz_pulses_share_an_origin_and_join_at_the_later_end(
    tmp_path: Path, posts: tuple[float, float]
) -> None:
    snapshot = gate_library(tmp_path / "library.yaml", posts=posts).snapshot()
    cfg = ModuleCfgFactory.from_core(
        snapshot.get_module("coupler.gates.cz"), context=snapshot.validation_context()
    )
    builder = TimelineBuilder(
        load_soccfg(2, 1), reps=1, initial_delay=0, relax_delay=0.02
    )
    builder.timeline_inc(0.1)
    builder.emit(cfg.build("cz"))
    program = builder.build()
    (shot,) = analyze(program).shots

    expected_start = tproc_ceil(program.soccfg, 0.1) + tproc_ceil(program.soccfg, 0.01)
    expected_end = expected_start + tproc_ceil(
        program.soccfg, generator_duration(program.soccfg, 0.101) + Fraction("0.04")
    )
    assert waves(shot) == [expected_start, expected_start]
    assert shot.body_end_cycle - shot.start_cycle == expected_end
    first, second = executed_words(program)[0]
    assert (first[1], second[1]) == (
        program.soccfg.deg2reg(17.0, gen_ch=0),
        program.soccfg.deg2reg(61.0, gen_ch=1),
    )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"freq": 5100.0}, "freq must match pulse_qubit1.freq"),
        ({"waveform": {"style": "const", "length": 0.3}}, "waveform.length must match"),
        ({"pre_delay": 0.05}, "pre_delay must match pulse_qubit1.pre_delay"),
        ({"freq": float("nan")}, "freq must be a finite scalar"),
        ({"gain": QickSweep1D("scan", 0.1, 0.2)}, "gain must be a finite scalar"),
        ({"phase": float("inf")}, "phase must be a finite scalar"),
        ({"pre_delay": float("inf")}, "pre_delay must be a finite scalar"),
        ({"post_delay": float("inf")}, "post_delay must be a finite scalar"),
        (
            {"waveform": {"style": "const", "length": 0.0}},
            "waveform.length must be a finite positive scalar",
        ),
    ],
)
def test_native_cz_rejects_invalid_pair(
    overrides: dict[str, object], message: str
) -> None:
    first = {
        "ch": 0,
        "nqz": 1,
        "freq": 5000.0,
        "gain": 0.1,
        "waveform": {"style": "const", "length": 0.1},
    }
    with pytest.raises(ValueError, match=rf"pulse_qubit2\.{message}"):
        CZGate.Cfg.model_validate(
            {
                "qubit1": "Q1",
                "qubit2": "Q2",
                "pulse_qubit1": first,
                "pulse_qubit2": {**first, "ch": 1, **overrides},
            }
        )


def arb_pulse(path: Path, ch: int, *, length: float | None) -> Pulse.Cfg:
    if length is not None:
        samples = WaveformSamples(np.array([0.0, length]), np.array([0.0, 0.25]), None)
        path.write_bytes(encode_npz(WaveformFile(samples, recipe_json=None)))
    return Pulse.Cfg(
        waveform=ArbWaveformCfg(data=path.stem, path=str(path)),
        ch=ch,
        nqz=1,
        freq=1000.0,
        gain=0.1,
    )


def test_native_cz_rejects_different_lengths_from_available_arb_assets(
    tmp_path: Path,
) -> None:
    first = arb_pulse(tmp_path / "first.npz", 0, length=0.1)
    second = arb_pulse(tmp_path / "second.npz", 1, length=0.3)
    with pytest.raises(ValueError, match=r"pulse_qubit2\.waveform\.length must match"):
        CZGate.Cfg(qubit1="Q1", qubit2="Q2", pulse_qubit1=first, pulse_qubit2=second)


def test_native_cz_retains_missing_arb_path_but_cannot_play_it(tmp_path: Path) -> None:
    first = arb_pulse(tmp_path / "missing.npz", 0, length=None)
    second = arb_pulse(tmp_path / "second.npz", 1, length=0.1)
    cfg = CZGate.Cfg(qubit1="Q1", qubit2="Q2", pulse_qubit1=first, pulse_qubit2=second)
    builder = TimelineBuilder(
        load_soccfg(2, 1), reps=1, initial_delay=0, relax_delay=0.02
    )
    builder.emit(cfg.build("cz"))
    with pytest.raises(FileNotFoundError, match=r"missing\.npz"):
        builder.build()


def test_cz_playback_knobs_set_both_lines_or_the_named_gain(tmp_path: Path) -> None:
    snapshot = gate_library(tmp_path / "library.yaml", posts=(0.0, 0.0)).snapshot()
    cfg = ModuleCfgFactory.from_core(
        snapshot.get_module("coupler.gates.cz"), context=snapshot.validation_context()
    )
    cfg.set_param("freq", QickSweep1D("scan", 900.0, 1000.0))
    cfg.set_param("length", QickSweep1D("scan", 0.101, 0.201))
    cfg.set_param("gain1", 0.2)
    cfg.set_param("gain2", 0.3)
    with pytest.raises(ValueError, match="phase"):
        cfg.set_param("phase", 0.0)

    builder = TimelineBuilder(
        load_soccfg(2, 1), reps=1, initial_delay=0, relax_delay=0.02
    )
    builder.add_loop("scan", 2)
    builder.emit(cfg.build("cz"))
    program = builder.build()
    [first, second] = executed_words(program)
    assert [pair[0][0] for pair in (first, second)] == [
        program.soccfg.freq2reg(freq, gen_ch=0) for freq in (900.0, 1000.0)
    ]
    assert [pair[0][4] for pair in (first, second)] == [
        int(
            generator_duration(program.soccfg, length)
            * program.soccfg["gens"][0]["f_fabric"]
        )
        for length in (0.101, 0.201)
    ]
    for line1, line2 in (first, second):
        assert (line1[0], line1[4]) == (line2[0], line2[4])
        assert line2[3] > line1[3] > 0
