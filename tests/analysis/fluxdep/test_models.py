import numpy as np
import pytest
from zcu_tools.analysis.fluxdep import models
from zcu_tools.analysis.fluxdep.models import (
    SpectrumResult,
    energy2linearform,
    energy2transition,
    spectrum_device_value_at_flux,
    transitions_with_freqs,
)
from zcu_tools.analysis.fluxdep.models import (
    TransitionDict as AnalysisTransitionDict,
)
from zcu_tools.analysis.fluxdep.search_models import (
    compile_transitions,
    count_max_evals,
)
from zcu_tools.analysis.spectrum import SpectrumData


@pytest.fixture
def aligned_spectrum() -> SpectrumResult:
    values = np.array([0.5])
    spectrum = SpectrumData(
        dev_values=values,
        fluxs=np.array([0.5]),
        freqs=np.array([4.0]),
        signals=np.array([[1j]]),
    )
    return SpectrumResult(
        offset=0.75,
        period=-2.0,
        device="bias",
        unit="V",
        spectrum=spectrum,
        points={
            "dev_values": values,
            "fluxs": spectrum["fluxs"],
            "freqs": spectrum["freqs"],
        },
        device_snapshot={"coil": {"value": 3.0, "unit": "A"}},
    )


@pytest.mark.parametrize(("flux", "expected"), [(0.5, 0.5), (0.0, 1.5)])
def test_device_value_at_flux_inverts_signed_spectrum_alignment(
    aligned_spectrum: SpectrumResult, flux: float, expected: float
) -> None:
    assert spectrum_device_value_at_flux(aligned_spectrum, flux=flux) == expected


@pytest.mark.parametrize(
    ("flux", "offset", "period", "diagnostic"),
    [
        (float("inf"), 0.75, 2.0, "flux"),
        (0.5, float("nan"), 2.0, "offset"),
        (0.5, 0.75, float("inf"), "period"),
        (0.5, 0.75, 0.0, "period"),
        (0.5, 1e308, 2.0, "device value"),
    ],
)
def test_device_value_at_flux_rejects_invalid_spectrum_alignment(
    aligned_spectrum: SpectrumResult,
    flux: float,
    offset: float,
    period: float,
    diagnostic: str,
) -> None:
    aligned_spectrum["offset"] = offset
    aligned_spectrum["period"] = period
    with pytest.raises(ValueError, match=diagnostic):
        spectrum_device_value_at_flux(aligned_spectrum, flux=flux)


@pytest.mark.parametrize(
    ("transition_sets", "levels"),
    [
        ([], 15),
        ([{"transitions": [(0, 2)], "mirror20": []}], 15),
        ([{"transitions": [(0, 18)]}, {"mirror17": [(0, 1)]}], 19),
        ([{"transitions": [(0, 16)]}, {"mirror20": [(0, 1)]}], 21),
    ],
)
def test_fit_model_energies_covers_all_transition_sets_on_gui_grid(
    transition_sets: list[AnalysisTransitionDict], levels: int
) -> None:
    fluxs = np.linspace(0.0, 1.0, 1000)

    energies = models.fit_model_energies((3.0, 0.8, 0.5), fluxs, transition_sets)

    assert energies.shape == (1000, levels)
    assert np.isfinite(energies).all()


def test_transitions_with_freqs_injects_only_set():
    base = AnalysisTransitionDict({"mirror": [(0, 1)]})
    # only sample_f set → only sample_f key added; r_f stays absent
    out = transitions_with_freqs(base, None, 9.5)
    assert out.get("sample_f") == 9.5
    assert "r_f" not in out
    # both set
    out2 = transitions_with_freqs(base, 5.5, 9.5)
    assert out2.get("r_f") == 5.5 and out2.get("sample_f") == 9.5
    # original not mutated
    assert "r_f" not in base and "sample_f" not in base


def test_required_levels_expand_high_order_frequencies_and_labels():
    transitions: AnalysisTransitionDict = {
        "transitions17": [(0, 1)],
        "mirror17": [(0, 1)],
        "sample_f": 10.0,
    }
    levels = count_max_evals(transitions)
    energies = np.zeros((1, levels))
    energies[:, 1] = 34.0
    frequencies, labels = energy2transition(energies, transitions)
    assert labels == ["17 0 -> 1", "17 0 -> 1 mirror"]
    np.testing.assert_allclose(frequencies, [[2.0, 8.0]])


def test_required_levels_preserve_basic_and_ignore_empty_dynamic_choices():
    transitions: AnalysisTransitionDict = {
        "transitions": [(0, 2)],
        "mirror17": [],
    }
    assert count_max_evals(transitions) == 3


def test_mirror_accepts_sample_f_without_r_f():
    energies = np.array([[0.0, 2.0]])
    transitions: AnalysisTransitionDict = {"mirror": [(0, 1)], "sample_f": 9.0}
    lines, labels = energy2transition(energies, transitions)
    np.testing.assert_array_equal(lines, [[7.0]])
    assert labels == ["0 -> 1 mirror"]


def test_mirror_without_sample_f_or_r_f_raises_consistently():
    energies = np.zeros((4, 4), dtype=np.float64)
    transitions: AnalysisTransitionDict = {"mirror": [(0, 1)]}
    with pytest.raises(ValueError, match="sample_f"):
        energy2linearform(energies, transitions)
    with pytest.raises(ValueError, match="sample_f"):
        compile_transitions(transitions, energies.shape[1])


def _linearform(transitions, energies):
    return energy2linearform(energies, transitions)


def _compiled(transitions, energies):
    return compile_transitions(transitions, energies.shape[1])


@pytest.mark.parametrize("build", [_linearform, _compiled])
def test_sample_f_is_not_required_without_mirror_transitions(build):
    energies = np.zeros((4, 4), dtype=np.float64)
    # An unselected category may still be present as an empty list.
    transitions: AnalysisTransitionDict = {
        "transitions": [(0, 1)],
        "mirror": [],
        "mirror blue": [],
        "mirror red": [],
    }
    build(transitions, energies)


@pytest.mark.parametrize("build", [_linearform, _compiled])
def test_mirror_transition_without_sample_f_raises_even_with_r_f(build):
    energies = np.zeros((4, 4), dtype=np.float64)
    transitions: AnalysisTransitionDict = {"mirror blue": [(0, 1)], "r_f": 7.0}
    with pytest.raises(ValueError, match="sample_f"):
        build(transitions, energies)
