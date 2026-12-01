"""Check FAST-DRAG asset registration and playback through public interfaces."""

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
    sample_waveform,
)
from zcu_tools.program.v2.modules.waveform import ArbWaveformCfg
from zcu_tools.resources.fast_drag_design_file import (
    default_fast_drag_name,
    unique_fast_drag_name,
)
from zcu_tools.resources.waveform_assets import (
    ArbWaveformDatabase,
    fast_drag_formula_recipe,
)

from tests.program._profiles import load_soccfg


def test_duplicate_registered_fast_drag_keeps_the_first_asset(tmp_path: Path) -> None:
    repository = ArbWaveformDatabase(tmp_path)
    base_key = default_fast_drag_name(8.0, 0.0)
    for beta_ns in (4.0, -4.0):
        key = unique_fast_drag_name(base_key, repository.list())
        recipe = fast_drag_formula_recipe(
            i_weights=(2.0,), beta_ns=beta_ns, duration_ns=8.0
        )
        repository.create_from_formula(key, recipe, overwrite=False)

    assert repository.list() == [base_key, f"{base_key}_2"]
    first = repository.load(base_key)
    second = repository.load(f"{base_key}_2")
    assert first.recipe is not None
    assert second.recipe == recipe
    assert first.peak_abs == pytest.approx(1.0)
    assert second.peak_abs == pytest.approx(1.0)
    np.testing.assert_allclose(first.idata, second.idata)
    np.testing.assert_allclose(first.qdata, -second.qdata)
    assert np.max(first.qdata[first.time < first.duration / 2]) > 0.0


@pytest.mark.parametrize(
    ("i_weights", "beta_ns", "duration_ns", "field"),
    [
        ((), 1.0, 80.0, "i_weights"),
        ((1.0,) * 8, 1.0, 80.0, "i_weights"),
        ((0.0, 0.0), 1.0, 80.0, "i_weights"),
        ((float("nan"),), 1.0, 80.0, "i_weights"),
        ((1.0,), float("inf"), 80.0, "beta_ns"),
        ((1.0,), 1.0, -80.0, "duration_ns"),
        ((1.0,), 1.0, float("inf"), "duration_ns"),
    ],
)
def test_recipe_builder_rejects_invalid_shape(
    i_weights: tuple[float, ...], beta_ns: float, duration_ns: float, field: str
) -> None:
    with pytest.raises(ValueError, match=field):
        fast_drag_formula_recipe(
            i_weights=i_weights, beta_ns=beta_ns, duration_ns=duration_ns
        )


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


def test_registered_fast_drag_recipe_preserves_shape_and_played_windows(
    tmp_path: Path,
) -> None:
    soccfg = load_soccfg()
    program = QickProgramV2(soccfg)
    generator = soccfg["gens"][0]
    sample_rate_mhz = generator["f_fabric"] * generator["samps_per_clk"]
    # Choose a whole-clock duration to isolate interpolation from clock rounding.
    duration_ns = 1e3 * soccfg.cycles2us(31, gen_ch=0)
    request = DesignRequest(
        duration_ns,
        4772.093,
        3,
        (
            AvoidLine(4832.093, 1.0, 1.0, 1),
            AvoidLine(4763.093, 0.8, 0.4, 2),
            AvoidLine(4791.093, 0.5, 0.1, 2),
        ),
    )
    shape = design(request).shape
    recipe = fast_drag_formula_recipe(
        i_weights=shape.i_weights, beta_ns=shape.beta_ns, duration_ns=duration_ns
    )

    repository = ArbWaveformDatabase(tmp_path)
    base_key = default_fast_drag_name(duration_ns, request.carrier_mhz)
    repository.create_from_formula(base_key, recipe, overwrite=False)
    loaded = repository.load(base_key)
    assert loaded.recipe is not None
    assert loaded.recipe.segments[0].formula == recipe.segments[0].formula
    assert loaded.duration == pytest.approx(duration_ns / 1e3)
    assert loaded.peak_abs == pytest.approx(1.0)
    expected = sample_waveform(
        duration_ns, shape, loaded.time / loaded.duration * duration_ns
    )
    assert loaded.idata == pytest.approx(
        expected.i / expected.magnitude.max(), abs=1e-12
    )
    assert loaded.qdata == pytest.approx(
        expected.q / expected.magnitude.max(), abs=1e-12
    )

    waveform = ArbWaveformCfg(data=base_key, path=str(repository.path_for(base_key)))
    idata, qdata = waveform.build("played").make_iqdata(0, program)
    assert qdata is not None
    time_us = np.arange(idata.size, dtype=np.float64) / sample_rate_mhz
    designed_dbc = evaluate(request, shape).window_dbc
    compared_orders = set()
    for line, expected_dbc in zip(request.avoid, designed_dbc, strict=True):
        if expected_dbc <= -60.0:
            continue
        compared_orders.add(line.photons)
        played_dbc = _played_window_dbc(
            line,
            carrier_mhz=request.carrier_mhz,
            time_us=time_us,
            envelope=idata + 1j * qdata,
        )
        assert played_dbc == pytest.approx(expected_dbc, abs=0.1), line
    assert compared_orders == {1, 2}
