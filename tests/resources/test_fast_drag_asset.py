"""Check FAST-DRAG formula registration and playback through public interfaces."""

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from qick.asm_v2 import QickProgramV2
from zcu_tools.analysis.fast_drag import (
    AvoidLine,
    DesignRequest,
    design,
    evaluate,
)
from zcu_tools.program.v2.modules.waveform import ArbWaveformCfg
from zcu_tools.resources.fast_drag_design_file import default_fast_drag_name
from zcu_tools.resources.waveform_assets import (
    ArbWaveformDatabase,
    fast_drag_formula_recipe,
    register_fast_drag_asset,
)

from tests.program._profiles import load_soccfg


@pytest.mark.parametrize("late_collision", [False, True], ids=["known", "late"])
def test_formula_registration_preserves_an_occupied_key_and_retries(
    tmp_path: Path, late_collision: bool
) -> None:
    repository = ArbWaveformDatabase(tmp_path)
    duration_ns = 8.0
    base_key = default_fast_drag_name(duration_ns, 0.0)
    first = fast_drag_formula_recipe(
        duration_ns=duration_ns, i_weights=(2.0,), beta_ns=4.0
    )
    second = fast_drag_formula_recipe(
        duration_ns=duration_ns, i_weights=(2.0,), beta_ns=-4.0
    )

    occupied = repository.list()
    repository.create_from_formula(base_key, first, overwrite=False)
    if not late_collision:
        occupied = repository.list()
    key = register_fast_drag_asset(
        base_key,
        occupied,
        create=lambda name: repository.create_from_formula(
            name, second, overwrite=False
        ),
    )

    assert key == f"{base_key}_2"
    assert repository.list() == [base_key, key]
    original, added = repository.load(base_key), repository.load(key)
    assert original.recipe == first
    assert added.recipe is not None and added.recipe == second
    assert added.recipe.render_samples_per_us == 10_000
    assert added.time.size == 81
    assert added.peak_abs == pytest.approx(1.0)
    np.testing.assert_array_equal(original.qdata, -added.qdata)


def _played_window_dbc(
    line: AvoidLine,
    *,
    carrier_mhz: float,
    time_us: NDArray[np.float64],
    envelope: NDArray[np.complex128],
) -> float:
    rf_mhz = np.linspace(
        line.freq_mhz - line.half_width_mhz,
        line.freq_mhz + line.half_width_mhz,
        129,
    )
    detunings = line.photons * (rf_mhz - carrier_mhz)
    order_envelope = envelope**line.photons
    amplitudes = np.exp(-2j * np.pi * np.outer(detunings, time_us)) @ order_envelope
    powers = np.abs(amplitudes) ** 2 / abs(order_envelope.sum()) ** 2
    return float(10 * np.log10(np.trapezoid(powers, dx=1 / (powers.size - 1))))


@pytest.mark.parametrize(
    ("duration_clocks", "far_line"),
    [(31, None), (19, AvoidLine(4902.093, 1.0, 1.0, 1))],
    ids=["near-windows", "far-one-photon-window"],
)
def test_registered_fast_drag_preserves_designed_window_power_at_playback(
    tmp_path: Path,
    duration_clocks: int,
    far_line: AvoidLine | None,
) -> None:
    soccfg = load_soccfg()
    program = QickProgramV2(soccfg)
    generator = soccfg["gens"][0]
    sample_rate_mhz = generator["f_fabric"] * generator["samps_per_clk"]
    # Choose a whole-clock duration to isolate interpolation from clock rounding.
    duration_ns = 1000 * soccfg.cycles2us(duration_clocks, gen_ch=0)
    lines = (
        AvoidLine(4832.093, 1.0, 1.0, 1),
        AvoidLine(4763.093, 0.8, 0.4, 2),
        AvoidLine(4791.093, 0.5, 0.1, 2),
    )
    if far_line is not None:
        lines = (far_line, *lines)
    request = DesignRequest(duration_ns, 4772.093, 3, lines)
    shape = design(request).shape
    recipe = fast_drag_formula_recipe(
        duration_ns=duration_ns, i_weights=shape.i_weights, beta_ns=shape.beta_ns
    )

    repository = ArbWaveformDatabase(tmp_path)
    key = default_fast_drag_name(duration_ns, request.carrier_mhz)
    repository.create_from_formula(key, recipe, overwrite=False)
    waveform = ArbWaveformCfg(data=key, path=str(repository.path_for(key)))
    idata, qdata = waveform.build("played").make_iqdata(0, program)
    assert qdata is not None
    time_us = np.arange(idata.size, dtype=np.float64) / sample_rate_mhz

    designed_dbc = evaluate(request, shape).window_dbc
    compared = set()
    for line, expected_dbc in zip(lines, designed_dbc, strict=True):
        if expected_dbc <= -60.0:
            continue
        played_dbc = _played_window_dbc(
            line,
            carrier_mhz=request.carrier_mhz,
            time_us=time_us,
            envelope=idata + 1j * qdata,
        )
        assert played_dbc == pytest.approx(expected_dbc, abs=0.1), line
        compared.add(line)
    assert {line.photons for line in compared} == {1, 2}
    if far_line is not None:
        assert far_line in compared
